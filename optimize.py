#!/usr/bin/env python3
"""Optimize inverter battery time-period settings for a TOU rate plan.

Pyomo GDP model, converted to a MILP and solved through a persistent
interface by HiGHS (default), Gurobi, or CPLEX (--solver).

All plan/rate/rider data comes from a YAML tariff file (--tariffs, default
tariffs.yaml: Georgia Power residential, June 2026 -- see that file for the
schema, sources, and plan details). Pick the plan to program for with
--plan (default overnight_advantage). For demand-charge plans (Georgia
Power's smart_usage), the demand charge bills the highest 60-minute grid
draw of the month in ANY hour, so charging watts count toward it; it enters
the cost objective at its monthly rate / 30.4.

All bill components are accounted for, not just energy rates: fuel cost
recovery (flat or per-period TOU fuel schedules as the tariff file
specifies per plan), the percent-of-bill riders, the municipal franchise
fee (--out-of-city for the lower rate), and the daily basic service charge.
Reported prices and costs are effective (all-in); --no-riders strips back
to bare tariff rates. The on-peak window is modeled every day although the
tariffs bill it weekdays only, because the inverters run one fixed daily
program.

The synthetic load includes a daily demand spike (--peak-demand-kw, default
22 kW, for --spike-hours starting at --spike-hour): real homes hit 20-25 kW
coincident peaks, and on demand-charge plans the demand charge bills
exactly that worst hour. Set --peak-demand-kw 0 for a smooth profile.

--load-csv FILE replaces the synthetic profile with real hourly interval
data (CSV 'timestamp,kwh' rows or Georgia Power's My Power Usage XLSX,
same formats as rate_compare.py; --from/--to bound the months used). Per
season, the energy objective uses the season's MEAN day, and the same
program settings are simultaneously simulated against the season's worst
real day -- the day containing the highest hourly draw -- whose grid draw
(load and charging alike) sets the billed demand. So the min-SOC floors
must hold enough reserve for a real spike day, not an average one.

The model: 24 one-hour slots. Each programmable period carries the settings
the inverter actually exposes: grid-charge watts, max discharge watts, and a
min-SOC below which it stops discharging. The solver simulates the inverter's
real behavior -- charge at the set watts until full; discharge up to the set
watts to serve load until SOC hits the period's min-SOC -- so energy
rationing is done with min-SOC floors, not hand-tuned trickle wattages.
Settings must be constant within at most --periods (default 6) blocks, and
the blocks are circular (the last wraps past midnight into the first). SOC
never drops below --min-soc and must end the day where it started.

Objectives, lexicographic (sequential solves): minimize daily grid cost;
fewest periods; highest min-SOC floors (hold reserve as long as possible);
full discharge watts (let the floor do the limiting); lowest charge watts
(spread charging across the cheap window). With --find-min-cap the battery
capacity becomes a decision variable, minimized right after cost: the result
is the smallest battery that still achieves the maximal possible savings.

Usage:
    optimize.py 20 40            # compare a 20 kWh and a 40 kWh battery
    optimize.py 96 --plan smart_usage
    optimize.py 96 --plan smart_usage --load-csv usage.xlsx
    optimize.py 30 --peak-frac 0.10 --efficiency 0.85
    optimize.py --find-min-cap   # smallest battery with maximal savings
"""

import argparse
import math
import os

import pyomo.environ as pyo
from pyomo.gdp import Disjunct, Disjunction

from tariffs import (
    DAYS_PER_MONTH,
    DEFAULT_TARIFFS,
    HOURS,
    filter_months,
    load_tariffs,
    read_load,
    seasonal_profiles,
    synthetic_load,
)

# flag -> (SolverFactory name, needs manual persistent updates). APPSI's
# HiGHS interface detects model changes automatically; the classic Gurobi
# and CPLEX persistent interfaces need the instance set once and every
# later objective/constraint registered explicitly. The neos-* entries run
# the solver remotely on the NEOS server (https://neos-server.org): no
# local license needed, but NEOS_EMAIL must be set and every lexicographic
# objective is a separate job submission, so expect minutes, not seconds.
# (NEOS no longer hosts Gurobi; CPLEX, Xpress, and MOSEK are its
# commercial MILP solvers.)
SOLVERS = {
    "highs": ("appsi_highs", False),
    "bonmin": ("bonmin", False),
    "cbc": ("appsi_cbc", False),
    "gurobi": ("appsi_gurobi", False),
    "cplex": ("appsi_cplex", False),
    "ipopt": ("appsi_ipopt", False),
    "gdpopt": ("gdpopt.ric", False),
    "mindtpy": ("mindtpy", False),
    "mosek": ("mosek_persistent", True),
    "scip": ("scip", False),
    "neos-cplex": ("cplex", False),
    "neos-xpress": ("fico-xpress", False),
    "neos-mosek": ("mosek", False),
}


def check_neos(solver_flag):
    if solver_flag.startswith("neos-") and not os.environ.get("NEOS_EMAIL"):
        raise SystemExit(
            "NEOS requires a contact email: export NEOS_EMAIL=you@example.com"
        )


# Per-backend native option names for thread count and relative MIP gap.
# The same native names work whether the backend is reached through APPSI
# or a classic persistent/direct interface; backends not listed keep their
# defaults.
THREAD_OPTION = {
    "highs": "threads",
    "gurobi": "Threads",
    "cplex": "threads",
    "xpress": "THREADS",
    "mosek": "MSK_IPAR_NUM_THREADS",
}
GAP_OPTION = {
    "highs": "mip_rel_gap",
    "gurobi": "MIPGap",
    "cplex": "mip_tolerances_mipgap",
    "xpress": "MIPRELSTOP",
    "mosek": "MSK_DPAR_MIO_TOL_REL_GAP",
}


def configure_solver(solver, solver_name, args):
    """Let the solver use multiple cores (default: all of them) and, if
    --mip-gap is set, stop at that relative optimality gap. Works for both
    APPSI wrappers (a <backend>_options dict) and classic persistent/direct
    solvers (a generic .options dict), keyed by the backend's native names."""
    n = args.threads or os.cpu_count()
    backend = (
        solver_name.replace("appsi_", "")
        .replace("_persistent", "")
        .replace("_direct", "")
    )
    # APPSI exposes <backend>_options; persistent/direct use generic .options.
    opts = getattr(solver, f"{backend}_options", None)
    if opts is None:
        opts = getattr(solver, "options", None)
    if opts is None:
        return
    # Pyomo's classic MOSEK interface sets parameters via putparam's
    # string/string form, so its values must be strings; APPSI wants native
    # numeric types.
    fmt = str if backend == "mosek" else (lambda v: v)
    if THREAD_OPTION.get(backend):
        opts[THREAD_OPTION[backend]] = fmt(n)
    if args.mip_gap and GAP_OPTION.get(backend):
        opts[GAP_OPTION[backend]] = fmt(args.mip_gap)


def hourly_prices(summer, args):
    """Effective all-in $/kWh (tariff energy rate, riders, fuel) per hour.
    The on-peak window is priced every day (one fixed daily program)."""
    mult, fmult = args.t.rider_multipliers(args.no_riders, args.out_of_city)
    rates = args.t.hourly_rates(args.plan, summer, weekday=True)
    return [rate * mult + fuel * fmult for rate, fuel in rates]


def demand_rate(args):
    """Effective $/kW-month demand charge for the chosen plan."""
    mult = args.t.rider_multipliers(args.no_riders, args.out_of_city)[0]
    return args.t.plans[args.plan]["demand"] * mult


def hourly_load(daily_kwh, args):
    return synthetic_load(
        args.t,
        daily_kwh,
        args.peak_frac,
        args.peak_demand_kw,
        args.spike_hours,
        args.spike_hour,
    )


def solve(cap_kwh, summer, args):
    """Returns (settings, flows, socs, load, prices, dem, chgs, cap) where
    settings[h] = (charge_kw, discharge_kw, min_soc_kwh), flows[h] =
    (actual_charge_kw, actual_discharge_kw), dem is the billed demand (kW)
    and chgs marks period boundaries. With cap_kwh=None the capacity is a
    decision variable: the solver returns the smallest capacity that still
    achieves the minimal cost.

    Boundary handling. Without a demand charge an optimal program only
    switches settings where the tariff rate changes, so boundaries are
    restricted to those hours by default (much smaller search; --any-boundary
    searches all 24). A demand charge breaks that -- the best program also
    switches on load features -- so the restriction is lossy there; instead
    the fast restricted solve seeds a MIP warm start for the exact
    full-boundary search."""
    prices = hourly_prices(summer, args)
    if args.profiles:
        load, peak_load = args.profiles[summer]
        daily_kwh = sum(load)
    else:
        daily_kwh = args.monthly_kwh / DAYS_PER_MONTH
        load = hourly_load(daily_kwh, args)
        peak_load = None
    dr = demand_rate(args)
    eta = args.efficiency
    free_cap = cap_kwh is None
    # A day's discharge can never exceed a day's load, so usable capacity
    # beyond one day's load buys nothing: a safe ceiling when the capacity
    # is free (and the bound the GDP transformation derives big-Ms from).
    worst_kwh = max(daily_kwh, sum(peak_load)) if peak_load else daily_kwh
    cap_max = worst_kwh / (1 - args.min_soc) if free_cap else float(cap_kwh)
    # Power limits are per inverter; all inverters run the same program.
    cmax = args.max_charge_w * args.inverters / 1000
    dmax = args.max_discharge_w * args.inverters / 1000
    has_design = peak_load is not None and dr

    common = (
        cap_kwh, summer, args, prices, load, peak_load, daily_kwh, dr, eta,
        free_cap, worst_kwh, cap_max, cmax, dmax, has_design,
    )
    if dr and not args.any_boundary:
        # Demand charge: the rate-change restriction is lossy, so use the
        # fast restricted solve only as a warm start for the full search.
        _, warm = _solve_model(*common, restrict=True, warm=None)
        return _solve_model(*common, restrict=False, warm=warm)[0]
    return _solve_model(*common, restrict=not args.any_boundary, warm=None)[0]


def _solve_model(
    cap_kwh, summer, args, prices, load, peak_load, daily_kwh, dr, eta,
    free_cap, worst_kwh, cap_max, cmax, dmax, has_design, restrict, warm,
):
    """Build the GDP model and run the lexicographic solve. restrict limits
    period boundaries to rate-change hours; warm (a {var-name: value} dict
    from a prior solution) seeds a HiGHS MIP warm start. Returns
    ((settings, flows, socs, load, prices, dem, chgs, cap), snapshot), where
    snapshot is this solution's {var-name: value} for warm-starting later."""
    m = pyo.ConcreteModel()
    H = range(HOURS)
    # Tight static bounds make gdp.mbigm derive small big-Ms (tight LP
    # relaxation, smaller branch-and-bound tree). When the capacity is fixed
    # the SOC floor is a constant, so soc/fl carry it as a real bound; when
    # capacity is a variable they keep [0, cap_max] and the floor stays a
    # constraint (m.soc >= min_soc * m.cap) to stay linear. Discharge can
    # never exceed that hour's load, so d/dp are bounded per hour -- a big
    # tightening in the many low-load (overnight) hours.
    soc_lb = 0.0 if free_cap else args.min_soc * cap_max
    m.cap = pyo.Var(bounds=(0, cap_max))  # battery capacity, kWh
    if not free_cap:
        m.cap.fix(cap_max)
    m.cw = pyo.Var(H, bounds=(0, cmax))  # charge-watts setting, kW
    m.dw = pyo.Var(H, bounds=(0, dmax))  # discharge-cap setting, kW
    m.fl = pyo.Var(H, bounds=(soc_lb, cap_max))  # min-SOC setting, kWh
    m.c = pyo.Var(H, bounds=(0, cmax))  # actual grid->battery, kW
    m.d = pyo.Var(H, bounds=lambda m, h: (0, min(dmax, load[h])))  # to load, kW
    m.soc = pyo.Var(range(HOURS + 1), bounds=(soc_lb, cap_max))  # kWh

    head = lambda h: (m.cap - m.soc[h]) / eta  # charge headroom, kW
    avail = lambda h: m.soc[h] - m.fl[h]  # dischargeable energy, kWh

    m.cons = pyo.ConstraintList()
    if free_cap:
        # Capacity is a variable, so the floor can't be a static bound.
        for t in range(HOURS + 1):
            m.cons.add(m.soc[t] >= args.min_soc * m.cap)
            m.cons.add(m.soc[t] <= m.cap)
        for h in H:
            m.cons.add(m.fl[h] >= args.min_soc * m.cap)
            m.cons.add(m.fl[h] <= m.cap)
    if dr:
        # Billed demand: the highest grid draw of any hour. The same program
        # runs every day, so one day's max is the month's max -- and grid
        # charging counts. A draw can't exceed the day's worst load plus a
        # full hour of charging.
        peaks = list(load) + (list(peak_load) if peak_load else [])
        dem_ub = min(worst_kwh, max(peaks) + cmax)
        m.dem = pyo.Var(bounds=(0, dem_ub))
    for h in H:
        # Actual flows never exceed the settings, the headroom, or the load
        # (load via d's bound); the disjunctions below pick which bound binds.
        m.cons.add(m.c[h] <= m.cw[h])
        m.cons.add(m.c[h] <= head(h))
        m.cons.add(m.d[h] <= m.dw[h])
        m.cons.add(m.soc[h + 1] == m.soc[h] + eta * m.c[h] - m.d[h])
        if dr:
            m.cons.add(m.dem >= load[h] - m.d[h] + m.c[h])
    m.cons.add(m.soc[HOURS] == m.soc[0])

    # One mode per period: grid-charge or discharge, not both.
    m.mode = Disjunction(H, rule=lambda m, h: [[m.dw[h] == 0], [m.cw[h] == 0]])

    # Inverter charge behavior: charge at the set watts until full.
    # c = min(cw, headroom); the chosen disjunct is the binding term.
    m.charge = Disjunction(
        H, rule=lambda m, h: [[m.c[h] >= m.cw[h]], [m.c[h] >= head(h)]]
    )

    # Inverter discharge behavior: serve load up to the set watts until
    # SOC hits the period's min-SOC. d = max(0, min(dw, load, avail));
    # the chosen disjunct is the binding term.
    m.discharge = Disjunction(
        H,
        rule=lambda m, h: [
            [m.d[h] >= m.dw[h], m.d[h] <= avail(h)],  # watt setting binds
            [m.d[h] >= load[h], m.d[h] <= avail(h)],  # load binds
            [m.d[h] == avail(h)],  # min-SOC floor binds
            [m.d[h] == 0, avail(h) <= 0],  # SOC at/below the floor
        ],
    )

    # Period boundary detection, circular (the last period wraps past
    # midnight into the first): each hour either keeps the previous hour's
    # settings or chg[h] starts a new period.
    def same_rule(d, h):
        prev = (h - 1) % HOURS
        d.keep = pyo.ConstraintList()
        for var in (m.cw, m.dw, m.fl):
            d.keep.add(var[h] == var[prev])

    m.same = Disjunct(H, rule=same_rule)
    m.chg = Disjunct(H)  # a new period: settings are free
    m.boundary = Disjunction(H, rule=lambda m, h: [m.same[h], m.chg[h]])

    n_changes = sum(m.chg[h].binary_indicator_var for h in H)
    m.cons.add(n_changes <= args.periods)

    # When restricted, allow period boundaries only at hours where the
    # tariff rate changes -- far fewer boundary binaries, much smaller tree.
    if restrict:
        rate_changes = {
            h for h in H if abs(prices[h] - prices[(h - 1) % HOURS]) > 1e-12
        }
        for h in H:
            if h not in rate_changes:
                m.chg[h].indicator_var.fix(False)

    if has_design:
        # Design day: the SAME settings run against the season's worst real
        # day. Its flows don't enter the energy objective (it's one day of
        # ~30) but its grid draw -- spikes and charging alike -- sets the
        # billed demand, so the program must genuinely survive it.
        m.cp = pyo.Var(H, bounds=(0, cmax))
        m.dp = pyo.Var(H, bounds=lambda m, h: (0, min(dmax, peak_load[h])))
        m.socp = pyo.Var(range(HOURS + 1), bounds=(soc_lb, cap_max))
        headp = lambda h: (m.cap - m.socp[h]) / eta
        availp = lambda h: m.socp[h] - m.fl[h]
        if free_cap:
            for t in range(HOURS + 1):
                m.cons.add(m.socp[t] >= args.min_soc * m.cap)
                m.cons.add(m.socp[t] <= m.cap)
        for h in H:
            m.cons.add(m.cp[h] <= m.cw[h])
            m.cons.add(m.cp[h] <= headp(h))
            m.cons.add(m.dp[h] <= m.dw[h])
            m.cons.add(m.socp[h + 1] == m.socp[h] + eta * m.cp[h] - m.dp[h])
            m.cons.add(m.dem >= peak_load[h] - m.dp[h] + m.cp[h])
        m.cons.add(m.socp[HOURS] == m.socp[0])
        m.chargep = Disjunction(
            H, rule=lambda m, h: [[m.cp[h] >= m.cw[h]], [m.cp[h] >= headp(h)]]
        )
        m.dischargep = Disjunction(
            H,
            rule=lambda m, h: [
                [m.dp[h] >= m.dw[h], m.dp[h] <= availp(h)],
                [m.dp[h] >= peak_load[h], m.dp[h] <= availp(h)],
                [m.dp[h] == availp(h)],
                [m.dp[h] == 0, availp(h) <= 0],
            ],
        )
    if not args.solver.startswith("gdpopt"):
        pyo.TransformationFactory("gdp.mbigm").apply_to(m)
    if warm:
        # Seed a MIP warm start: copy the prior solution's variable values
        # (continuous flows/SOC and the transformation's binaries) by name.
        for v in m.component_data_objects(pyo.Var, active=True):
            if warm.get(v.name) is not None:
                v.set_value(warm[v.name], skip_validation=True)
    # Daily-equivalent cost: energy plus the demand charge at its monthly
    # rate spread over the month's days.
    cost = sum((load[h] - m.d[h] + m.c[h]) * prices[h] for h in H)
    if dr:
        cost = cost + m.dem * dr / DAYS_PER_MONTH
    objectives = [
        # Canonicalize among cost ties: fewest periods, hold the highest
        # reserve floors, run discharge at full watts (the floor does the
        # limiting), charge at the lowest watts that still fill in time.
        ("cost", cost, pyo.minimize),
        ("periods", n_changes, pyo.minimize),
        ("reserve", sum(m.fl[h] for h in H), pyo.maximize),
        ("dwatts", sum(m.dw[h] for h in H), pyo.maximize),
        ("cwatts", sum(m.cw[h] for h in H), pyo.minimize),
    ]
    if free_cap:
        # Right after cost: the smallest battery that still achieves the
        # maximal savings, before any tie-breaking on the schedule shape.
        objectives.insert(1, ("capacity", m.cap, pyo.minimize))
    # The persistent interfaces push only the new objective and lex
    # constraint to the solver each round instead of rebuilding the model;
    # NEOS ships the whole model to the remote server every round.
    solver_name, manual = SOLVERS[args.solver]
    neos = args.solver.startswith("neos-")
    solver = (
        pyo.SolverManagerFactory("neos") if neos else pyo.SolverFactory(solver_name)
    )
    if not neos:
        configure_solver(solver, solver_name, args)
    # Enable the MIP warm start from the seeded variable values. APPSI
    # wrappers take it via config.warmstart; legacy direct solvers (e.g.
    # MOSEKDirect) take warmstart=True on solve() when warm-start capable.
    warm_kw = {}
    if warm and not neos:
        if getattr(getattr(solver, "config", None), "warmstart", None) is not None:
            solver.config.warmstart = True
        elif getattr(solver, "warm_start_capable", lambda: False)():
            warm_kw["warmstart"] = True

    if manual:
        solver.set_instance(m)
    for name, expr, sense in objectives:
        obj = pyo.Objective(expr=expr, sense=sense)
        m.add_component(f"obj_{name}", obj)
        if manual:
            solver.set_objective(obj)
        if neos:
            res = solver.solve(m, opt=solver_name, tee=args.stream_solver)
        else:
            res = solver.solve(m, tee=args.stream_solver, **warm_kw)
        tc = res.solver.termination_condition
        if tc != pyo.TerminationCondition.optimal:
            raise RuntimeError(
                f"solver returned {tc} on objective '{name}' "
                f"(battery={cap_kwh} kWh, summer={summer})"
            )
        v = pyo.value(expr)
        obj.deactivate()
        tol = 1e-6 * max(1.0, abs(v))
        bound = (expr <= v + tol) if sense == pyo.minimize else (expr >= v - tol)
        lex = pyo.Constraint(expr=bound)
        m.add_component(f"lex_{name}", lex)
        if manual:
            solver.add_constraint(lex)

    def val(v):
        x = pyo.value(v)
        return 0.0 if abs(x) < 1e-9 else x

    settings = [(val(m.cw[h]), val(m.dw[h]), val(m.fl[h])) for h in H]
    flows = [(val(m.c[h]), val(m.d[h])) for h in H]
    socs = [val(m.soc[h]) for h in range(HOURS + 1)]
    # Period boundaries from the model's own indicators: the per-hour
    # settings can drift by (big-M x integrality tolerance) within one
    # period, so re-deriving boundaries from the floats splits periods
    # that the model holds equal.
    chgs = [pyo.value(m.chg[h].binary_indicator_var) > 0.5 for h in H]
    if dr:
        dem = val(m.dem)
    else:
        dem = max(load[h] - d + c for h, (c, d) in zip(H, flows))
    result = (settings, flows, socs, load, prices, dem, chgs, val(m.cap))
    snapshot = {
        v.name: v.value
        for v in m.component_data_objects(pyo.Var, active=True)
        if v.value is not None
    }
    return result, snapshot


def segments(settings, changes):
    """Chronological slot table for programming the inverter, which is
    entered as start times in time order beginning at 00:00. Boundaries are
    every settings change plus a forced 00:00, so a period that runs across
    midnight is split into a trailing slot (..-24:00) and a leading slot
    (00:00-..) with identical settings -- exactly how you'd enter it.
    Returns (start, end, settings) tuples in order; within a period the
    hourly settings carry big-M tolerance noise (well under a watt), so each
    reports its mean."""
    bounds = sorted({0, *(h for h in range(HOURS) if changes[h])})
    segs = []
    for i, s in enumerate(bounds):
        e = bounds[i + 1] if i + 1 < len(bounds) else HOURS
        mean = tuple(
            sum(settings[h][k] for h in range(s, e)) / (e - s) for k in range(3)
        )
        segs.append((s, e, mean))
    return segs


def schedule_cost(flows, load, prices):
    return sum((load[h] - dh + ch) * prices[h] for h, (ch, dh) in enumerate(flows))


def report(cap_kwh, summer, settings, flows, socs, load, prices, dem, chgs, args):
    n = args.inverters
    pct = lambda x: f"{round(100 * x / cap_kwh)}%"
    print(f"\n--- {args.t.season_label(summer)} ---")
    print(
        f"(watts shown are PER INVERTER = system total / {n}; "
        f"program all {n} inverters identically)"
    )
    print(
        f"{'Period':<8}{'Time':<14}{'Grid charge':<18}"
        f"{'Battery discharge':<20}{'Min SOC':<9}{'SOC start -> end'}"
    )
    segs = segments(settings, chgs)
    for i, (s, e, (cwv, dwv, flv)) in enumerate(segs, 1):
        e_c = sum(flows[h][0] for h in range(s, e))
        e_d = sum(flows[h][1] for h in range(s, e))
        end = "24:00" if e == HOURS else f"{e:02d}:00"
        time = f"{s:02d}:00-{end}"
        if e_c > 1e-6:
            charge, disch, minsoc = f"ON  @ {round(cwv * 1000 / n):>5} W", "0 W", "-"
        elif e_d > 1e-6:
            charge, disch, minsoc = "off", f"max {round(dwv * 1000 / n):>5} W", pct(flv)
        else:
            charge, disch, minsoc = "off", "0 W", "-"
        print(
            f"{i:<8}{time:<14}{charge:<18}{disch:<20}{minsoc:<9}"
            f"{pct(socs[s])} -> {pct(socs[e])}"
        )
    # A False boundary at 00:00 means a single setting ran across midnight
    # and was split into the first and last slots for chronological entry.
    if not chgs[0] and len(segs) > 1:
        print(
            f"(periods 1 and {len(segs)} are one setting that runs across "
            "midnight -- the inverter wraps the last slot into the first)"
        )

    base = sum(load[h] * prices[h] for h in range(HOURS))
    cost = schedule_cost(flows, load, prices)
    dr = demand_rate(args)
    # Without a battery the billed demand is the worst real hour (design
    # day) when interval data is loaded, else the profile max.
    dem0 = max(args.profiles[summer][1]) if args.profiles else max(load)
    mult = args.t.rider_multipliers(args.no_riders, args.out_of_city)[0]
    basic = args.t.basic_per_day * mult * DAYS_PER_MONTH
    bill = cost * DAYS_PER_MONTH + dem * dr + basic
    bill0 = base * DAYS_PER_MONTH + dem0 * dr + basic
    print(f"Daily energy cost: ${cost:.2f}   (no battery: ${base:.2f})")
    if dr:
        print(
            f"Billed demand: {dem:.1f} kW = ${dem * dr:.0f}/month   "
            f"(no battery: {dem0:.1f} kW = ${dem0 * dr:.0f}/month)"
        )
    print(
        f"Monthly bill: ${bill:.0f}   "
        f"(no battery: ${bill0:.0f},  saves ${bill0 - bill:.0f}/month)"
    )

    if args.verbose:
        print(
            f"\n(hourly table: kW values are SYSTEM totals, all {n} inverters "
            f"combined; c/kWh is effective all-in)"
        )
        print(
            f"{'Hour':<6}{'c/kWh':<8}{'Load kW':<9}{'ChgSet':<8}"
            f"{'DisSet':<8}{'Floor':<7}{'Chg kW':<8}{'Dis kW':<8}"
            f"{'Grid kW':<9}{'SOC %'}"
        )
        for h in range(HOURS):
            cwv, dwv, flv = settings[h]
            ch, dh = flows[h]
            grid = load[h] - dh + ch
            print(
                f"{h:02d}:00 {prices[h] * 100:<8.1f}"
                f"{load[h]:<9.2f}{cwv:<8.2f}{dwv:<8.2f}{pct(flv):<7}"
                f"{ch:<8.2f}{dh:<8.2f}{grid:<9.2f}"
                f"{round(100 * socs[h + 1] / cap_kwh)}%"
            )
    return bill0 - bill


def main():
    p = argparse.ArgumentParser(
        description="MILP optimizer for inverter battery time-period settings."
    )
    p.add_argument(
        "battery_kwh",
        nargs="*",
        type=float,
        help="battery size(s) in kWh to optimize for",
    )
    p.add_argument(
        "--find-min-cap",
        action="store_true",
        help="find the smallest battery capacity that achieves the maximal "
        "possible savings, and report its schedule",
    )
    p.add_argument(
        "--tariffs",
        metavar="FILE",
        default=DEFAULT_TARIFFS,
        help="tariff YAML file (default: tariffs.yaml next to the scripts)",
    )
    p.add_argument(
        "--plan",
        default="overnight_advantage",
        help="rate plan (a key under 'plans' in the tariff file; default "
        "overnight_advantage)",
    )
    p.add_argument("--monthly-kwh", type=float, default=6000)
    p.add_argument(
        "--peak-frac",
        type=float,
        default=0.075,
        help="fraction of usage during the on-peak window (default 0.075)",
    )
    p.add_argument(
        "--peak-demand-kw",
        type=float,
        default=22.0,
        help="real max household demand, hit daily in the load profile "
        "(default 22; 0 disables the spike)",
    )
    p.add_argument(
        "--spike-hours",
        type=int,
        default=2,
        help="length of the daily demand spike, hours (default 2)",
    )
    p.add_argument(
        "--spike-hour",
        type=int,
        default=17,
        help="start hour of the daily spike (default 17:00)",
    )
    p.add_argument(
        "--load-csv",
        metavar="FILE",
        help="hourly interval data (CSV 'timestamp,kwh' rows or the Georgia "
        "Power My Power Usage XLSX); replaces the synthetic load profile",
    )
    p.add_argument(
        "--from",
        dest="from_month",
        metavar="YYYY-MM",
        help="ignore interval data before this month",
    )
    p.add_argument(
        "--to",
        dest="to_month",
        metavar="YYYY-MM",
        help="ignore interval data after this month (e.g. to cut off months "
        "already shaped by an existing battery)",
    )
    p.add_argument(
        "--no-riders",
        action="store_true",
        help="use bare tariff rates without fuel/DSM/ECCR/franchise/basic multipliers",
    )
    p.add_argument(
        "--out-of-city",
        action="store_true",
        help="use the outside-city-limits municipal franchise fee",
    )
    p.add_argument(
        "--efficiency",
        type=float,
        default=0.90,
        help="battery round-trip efficiency (default 0.90)",
    )
    p.add_argument("--min-soc", type=float, default=0.20)
    p.add_argument(
        "--inverters",
        type=int,
        default=3,
        help="number of inverters sharing the same settings (default 3)",
    )
    p.add_argument(
        "--max-charge-w",
        type=float,
        default=10000,
        help="max grid-charge power PER INVERTER, W (default 10000)",
    )
    p.add_argument(
        "--max-discharge-w",
        type=float,
        default=10000,
        help="max discharge power PER INVERTER, W (default 10000)",
    )
    p.add_argument(
        "--periods",
        type=int,
        default=6,
        help="max programmable time periods (default 6)",
    )
    p.add_argument("--season", choices=["both", "summer", "other"], default="both")
    p.add_argument(
        "--solver",
        choices=sorted(SOLVERS),
        default="highs",
        help="MILP solver to use (default highs; neos-* run remotely on "
        "NEOS and need NEOS_EMAIL set)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=0,
        help="solver worker threads (default 0 = all cores; "
        "HiGHS/Gurobi/CPLEX/Xpress/MOSEK)",
    )
    p.add_argument(
        "--mip-gap",
        type=float,
        default=0.0,
        help="relative MIP gap, e.g. 0.01 for 1%% (default 0 = exact). A "
        "small gap can solve the demand-charge model much faster; the "
        "reported cost is then within the gap of optimal",
    )
    p.add_argument(
        "--any-boundary",
        action="store_true",
        help="allow period boundaries at any hour, not just hours where the "
        "tariff rate changes (slower; only helps when a load-driven boundary "
        "beats every rate-change hour)",
    )
    p.add_argument(
        "--stream-solver",
        action="store_true",
        help="stream solver log output (tee=True)",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="print the hour-by-hour schedule"
    )
    args = p.parse_args()
    if not args.battery_kwh and not args.find_min_cap:
        p.error("provide battery size(s) and/or --find-min-cap")
    check_neos(args.solver)
    args.t = load_tariffs(args.tariffs)
    if args.plan not in args.t.plans:
        p.error(
            f"unknown plan '{args.plan}'; {args.tariffs} defines: "
            + ", ".join(sorted(args.t.plans))
        )

    print(
        f"Plan: {args.t.plans[args.plan]['title']}  "
        f"(riders {'EXCLUDED' if args.no_riders else 'included'}, "
        f"tariffs: {args.tariffs})"
    )
    seasons = {"both": [True, False], "summer": [True], "other": [False]}[args.season]
    args.profiles = None
    if args.load_csv:
        months = filter_months(read_load(args.load_csv), args.from_month, args.to_month)
        args.profiles = {s: seasonal_profiles(months, args.t, s) for s in seasons}
        keys = sorted(months)
        print(
            f"Load: {args.load_csv}, {len(months)} month(s) "
            f"{keys[0][0]}-{keys[0][1]:02d} .. {keys[-1][0]}-{keys[-1][1]:02d}"
        )
        for s in seasons:
            mean, peak = args.profiles[s]
            print(
                f"  {args.t.season_label(s)}: mean {sum(mean):.1f} "
                f"kWh/day, design-day peak {max(peak):.1f} kW"
            )
    else:
        daily = args.monthly_kwh / DAYS_PER_MONTH
        spike = (
            f", daily {args.peak_demand_kw:g} kW spike "
            f"{args.spike_hour:02d}:00-"
            f"{(args.spike_hour + args.spike_hours) % 24:02d}:00"
            if args.peak_demand_kw
            else ""
        )
        print(
            f"Usage: {args.monthly_kwh:.0f} kWh/month = {daily:.1f} kWh/"
            f"day, {100 * args.peak_frac:.1f}% during the on-peak window{spike}"
        )
    print(
        f"Round-trip efficiency {args.efficiency:.0%}, "
        f"SOC floor {args.min_soc:.0%}, "
        f"{args.inverters} inverters @ {args.max_charge_w:.0f} W charge / "
        f"{args.max_discharge_w:.0f} W discharge each"
    )
    caps = list(args.battery_kwh)
    if args.find_min_cap:
        need = {summer: solve(None, summer, args)[-1] for summer in seasons}
        # Round up so the reported size never falls short of max savings.
        best = math.ceil(max(need.values()) * 100) / 100
        per_season = ", ".join(
            f"{args.t.season_label(s)} needs {c:.2f} kWh" for s, c in need.items()
        )
        note = f" ({per_season})" if len(need) > 1 else ""
        print(f"\nSmallest capacity with maximal savings: {best:g} kWh{note}")
        caps.append(best)
    for cap in caps:
        print(
            f"\n{'=' * 66}\nBattery: {cap:g} kWh "
            f"({cap * (1 - args.min_soc):g} kWh usable)\n{'=' * 66}"
        )
        savings = {}
        for summer in seasons:
            settings, flows, socs, load, prices, dem, chgs, _ = solve(cap, summer, args)
            savings[summer] = report(
                cap, summer, settings, flows, socs, load, prices, dem, chgs, args
            )
        if len(seasons) == 2:
            annual = (
                savings[True] * args.t.summer_month_count
                + savings[False] * args.t.winter_month_count
            )
            print(f"\nEstimated annual savings vs no battery: ${annual:.0f}")


if __name__ == "__main__":
    main()
