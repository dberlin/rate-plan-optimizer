#!/usr/bin/env python3
"""Single-objective (pymoo / PSO) optimizer for inverter battery settings.

A fast heuristic alternative to the MILP in optimize.py. At a fixed capacity
and known demand rate the bill is a single scalar -- daily energy cost plus
the billed demand at its rate -- so this minimizes that scalar directly with
particle-swarm optimization (PSO):

    minimize  (daily energy cost + billed-demand kW x demand rate / 30.4)

Each candidate program is scored by directly simulating the exact greedy
inverter (the same model optimize.py encodes) on the mean day and -- with a
demand charge and real interval data -- the worst day, taking the greedy
cyclic steady state. (An earlier version traced the energy/demand Pareto
front with NSGA-II; a head-to-head found PSO reaches the same bill in ~1/9th
the time, and the front was only ever collapsed to the bill anyway.)

This is heuristic, so the result is near-optimal, not provably optimal like
the MILP. The greedy *model* matches the MILP exactly (transplanting the
MILP's schedule into this simulator reproduces its bill); the gap is purely
findability -- the EA may miss a finely-tuned schedule the MILP's branch-and-
bound nails, especially the precise demand-shaving programs on demand plans.

Speed comes from two layers of parallelism (joblib). Within a generation the
whole swarm is simulated in one batched numpy pass (build_settings_batch +
simulate_batch). Across the search, --islands independent PSO swarms go in
parallel on separate cores -- numpy's elementwise sim is single-threaded, so
the cores would otherwise idle -- and the best of them is taken (PSO is
stochastic, so best-of-N improves robustness).

The program is parameterized for the optimizer as N period boundaries (the
first fixed at 00:00), then per period an "action" and a floor fraction:
action a in (0,1] charges at a*max-watts; a in [-1,0) discharges at
|a|*max-watts to the period's floor; a near 0 is idle. Giving discharge both
its watts and its floor matters -- limiting the watts spreads the battery
over more peak hours, which the floor alone cannot do. --find-min-cap sweeps
this solver over a grid of capacities (find_min_capacity), not a free
capacity variable.

Usage:
    optimize_moo.py 96 --plan smart_usage --load-csv usage.xlsx
    optimize_moo.py 40 --plan overnight_advantage --season summer
    optimize_moo.py 96 --plan smart_usage --load-csv usage.xlsx --pop 200 --gen 400
    optimize_moo.py 96 --plan smart_usage --load-csv usage.xlsx --islands 16 --gen 300
"""

import argparse
import math
import os

import numpy as np
from joblib import Parallel, delayed
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

from optimize import (
    DAYS_PER_MONTH,
    HOURS,
    demand_rate,
    hourly_load,
    hourly_prices,
    report,
)
from tariffs import (
    DEFAULT_TARIFFS,
    filter_months,
    load_tariffs,
    read_load,
    seasonal_profiles,
)


def params_to_settings(x, N, cmax, dmax, cap, floor):
    """Decode an optimizer vector -> per-hour (cw, dw, fl). x = N-1 period
    boundaries (first period starts at 00:00), then N actions, then N floor
    fractions. Action a in (0,1] charges at a*cmax; a in [-1,0) discharges at
    |a|*dmax to the floor set by that period's floor-fraction; a near 0 is
    idle. Discharge gets BOTH watts (|a|) and floor: limiting watts spreads
    the battery over more peak hours, which the floor alone cannot do."""
    starts = [0] + [int(round(b)) % HOURS for b in x[: N - 1]]
    acts = x[N - 1 : 2 * N - 1]
    flrs = x[2 * N - 1 : 3 * N - 1]
    pairs = sorted(zip(starts, acts, flrs), key=lambda p: p[0])
    seg_start = [p[0] for p in pairs]
    seg_act = [p[1] for p in pairs]
    seg_fl = [p[2] for p in pairs]
    settings = []
    for h in range(HOURS):
        i = max(j for j in range(len(seg_start)) if seg_start[j] <= h)
        a, f = seg_act[i], seg_fl[i]
        if a > 0.05:
            settings.append((min(a, 1.0) * cmax, 0.0, floor))  # charge
        elif a < -0.05:
            fl = floor + min(1.0, max(0.0, f)) * (cap - floor)
            settings.append((0.0, min(-a, 1.0) * dmax, fl))  # discharge
        else:
            settings.append((0.0, 0.0, floor))  # idle
    return settings


def simulate(load, settings, eta, cap, floor):
    """Greedy inverter on one day to its cyclic steady state. Returns
    (flows[(c,d)], socs[0..24], peak grid draw)."""
    s = cap
    for _ in range(80):
        s0 = s
        for h in range(HOURS):
            cw, dw, fl = settings[h]
            c = min(cw, max(0.0, (cap - s) / eta))
            d = min(dw, load[h], max(0.0, s - fl))
            s = min(cap, max(floor, s + eta * c - d))
        if abs(s - s0) < 1e-7:
            break
    flows, socs, peak = [], [s], 0.0
    for h in range(HOURS):
        cw, dw, fl = settings[h]
        c = min(cw, max(0.0, (cap - s) / eta))
        d = min(dw, load[h], max(0.0, s - fl))
        s = min(cap, max(floor, s + eta * c - d))
        flows.append((c, d))
        socs.append(s)
        peak = max(peak, load[h] - d + c)
    return flows, socs, peak


def build_settings_batch(prog, N, cmax, dmax, cap, floor):
    """Vectorized params_to_settings over a whole population. prog is
    (P, 3N-1); cap, floor are (P,). Returns cw, dw, fl arrays (P, HOURS).
    The per-hour period assignment is done with a stable sort + a running
    count of starts <= h, so the whole population is built without a
    per-candidate Python loop over the hard part."""
    P = prog.shape[0]
    bnd = np.mod(np.round(prog[:, : N - 1]).astype(int), HOURS)
    starts = np.concatenate([np.zeros((P, 1), int), bnd], axis=1)  # (P, N)
    acts = prog[:, N - 1 : 2 * N - 1]
    flrs = prog[:, 2 * N - 1 : 3 * N - 1]
    order = np.argsort(starts, axis=1, kind="stable")
    ss = np.take_along_axis(starts, order, axis=1)
    sa = np.take_along_axis(acts, order, axis=1)
    sf = np.take_along_axis(flrs, order, axis=1)
    rows = np.arange(P)
    cw = np.zeros((P, HOURS))
    dw = np.zeros((P, HOURS))
    fl = np.tile(floor[:, None], (1, HOURS))
    for h in range(HOURS):
        idx = np.clip((ss <= h).sum(axis=1) - 1, 0, N - 1)  # binding segment
        a = sa[rows, idx]
        f = sf[rows, idx]
        ch = a > 0.05
        di = a < -0.05
        cw[ch, h] = np.minimum(a[ch], 1.0) * cmax
        dw[di, h] = np.minimum(-a[di], 1.0) * dmax
        fl[di, h] = floor[di] + np.clip(f[di], 0.0, 1.0) * (cap[di] - floor[di])
    return cw, dw, fl


def simulate_batch(load, cw, dw, fl, eta, cap, floor, prices):
    """Vectorized greedy simulation of a whole population to the cyclic
    steady state. cw, dw, fl are (P, HOURS); load, prices are (HOURS,);
    cap, floor are (P,). The 24-hour recursion runs on numpy arrays over the
    population, so it executes once per generation rather than once per
    individual. Returns (energy $/day (P,), peak grid draw (P,))."""
    s = cap.copy()
    for _ in range(80):
        s0 = s
        for h in range(HOURS):
            c = np.minimum(cw[:, h], np.maximum(0.0, (cap - s) / eta))
            d = np.minimum(
                np.minimum(dw[:, h], load[h]), np.maximum(0.0, s - fl[:, h])
            )
            s = np.minimum(cap, np.maximum(floor, s + eta * c - d))
        if np.max(np.abs(s - s0)) < 1e-6:
            break
    energy = np.zeros(len(cap))
    peak = np.zeros(len(cap))
    for h in range(HOURS):
        c = np.minimum(cw[:, h], np.maximum(0.0, (cap - s) / eta))
        d = np.minimum(np.minimum(dw[:, h], load[h]), np.maximum(0.0, s - fl[:, h]))
        draw = load[h] - d + c
        energy += draw * prices[h]
        peak = np.maximum(peak, draw)
        s = np.minimum(cap, np.maximum(floor, s + eta * c - d))
    return energy, peak


class BatteryProblem(Problem):
    """Single objective: the scalar bill (daily energy cost + billed demand kW
    x demand rate / 30.4) at a fixed capacity. The decision vector is the
    boundary/action/floor parameterization above. Evaluated in a vectorized
    way: the whole swarm's programs are simulated together with numpy."""

    def __init__(self, mean_load, design_load, prices, eta, min_soc, cap,
                 cap_max, N, cmax, dmax, dr):
        self.mean_load = mean_load
        self.design_load = design_load
        self.prices = prices
        self.eta = eta
        self.min_soc = min_soc
        self.cap = cap  # fixed capacity
        self.cap_max = cap_max
        self.N = N
        self.cmax = cmax
        self.dmax = dmax
        self.dr = dr  # demand $/kW-month; folds demand into the scalar bill
        self.free_cap = False
        # N-1 boundaries, N actions in [-1,1], N floor fractions in [0,1].
        xl = [1.0] * (N - 1) + [-1.0] * N + [0.0] * N
        xu = [float(HOURS - 1)] * (N - 1) + [1.0] * N + [1.0] * N
        # Single objective: at a fixed capacity and known demand rate the bill
        # is the scalar energy + demand*rate, so a single-objective EA (PSO)
        # optimizes it directly -- no Pareto front to trace.
        super().__init__(
            n_var=3 * N - 1, n_obj=1, n_ieq_constr=0,
            xl=np.array(xl), xu=np.array(xu),
        )

    def cap_floor_prog(self, x):
        return self.cap, self.min_soc * self.cap, x

    def evaluate_batch(self, X):
        """X is (P, n_var). Returns (energy (P,), demand (P,), cap (P,))."""
        P = X.shape[0]
        cap = np.full(P, float(self.cap))
        floor = self.min_soc * cap
        cw, dw, fl = build_settings_batch(X, self.N, self.cmax, self.dmax, cap, floor)
        energy, peak = simulate_batch(
            self.mean_load, cw, dw, fl, self.eta, cap, floor, self.prices
        )
        if self.design_load is not None:
            _, dpeak = simulate_batch(
                self.design_load, cw, dw, fl, self.eta, cap, floor, self.prices
            )
            peak = np.maximum(peak, dpeak)
        return energy, peak, cap

    def _evaluate(self, X, out, *args, **kwargs):
        energy, peak, _ = self.evaluate_batch(X)
        # Daily-equivalent bill: energy $/day + demand $/kW-month / 30.4.
        out["F"] = (energy + peak * self.dr / DAYS_PER_MONTH).reshape(-1, 1)


def _run_pso(problem, pop_size, n_gen, seed):
    """One PSO run on the scalar-bill problem; returns (best bill, best x).
    Module-level so joblib's process backend can ship it to a worker. PSO is a
    single-objective swarm optimizer -- on the head-to-head it matched NSGA-II's
    bill (both reach the same optimum) at ~1/9th the wall time, so it replaces
    the multi-objective search now that the bill is a single scalar."""
    res = minimize(
        problem, PSO(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False
    )
    return float(np.min(res.F)), np.array(res.X, dtype=float).ravel()


def _cap_island(bundle, cap, pop, gen, seed):
    """Best monthly variable bill (energy + demand, pre-rider) achievable at a
    FIXED capacity, from one quick PSO run. Module-level so joblib can ship it
    to a worker; it runs no nested joblib of its own. The pre-rider variable
    bill is enough to choose a capacity -- riders are a monotonic multiplier and
    the basic charge is constant, so neither moves the argmin."""
    mean_load, design_load, prices, eta, min_soc, N, cmax, dmax, dr = bundle
    problem = BatteryProblem(
        mean_load, design_load, prices, eta, min_soc, cap, cap, N, cmax, dmax, dr
    )
    bill, _ = _run_pso(problem, pop, gen, seed)  # daily-equivalent bill
    return bill * DAYS_PER_MONTH


def _cap_sweep(bundle, caps, pop, gen, jobs, restarts, base_seed):
    """Monthly variable bill at each capacity, best of `restarts` independent
    single-island runs, all (cap, restart) jobs fanned across cores at once."""
    tasks = [(i, cap, r) for i, cap in enumerate(caps) for r in range(restarts)]
    out = Parallel(n_jobs=jobs)(
        delayed(_cap_island)(bundle, cap, pop, gen, base_seed + 1009 * i + r)
        for i, cap, r in tasks
    )
    bills = [math.inf] * len(caps)
    for (i, _, _), b in zip(tasks, out):
        bills[i] = min(bills[i], b)
    return bills


def find_min_capacity(summer, args):
    """Smallest battery within --savings-tol $/month of the maximal savings.

    Found by sweeping capacity and solving the reliable fixed-cap bill problem
    at each size -- NOT by making capacity a free decision variable. Letting an
    EA choose the capacity fails badly here: it never populates good small-
    capacity schedules, so the bill-minimizing point drifts to cap_max and the
    reported size comes out 2-6x too large. The fixed-cap solver, by contrast,
    traces the savings-vs-capacity curve, so the smallest capacity that reaches
    the plateau (the knee) is well defined. Returns (cap, [(cap, $/mo), ...])
    where the list is the swept curve for display."""
    prices = hourly_prices(summer, args)
    if args.profiles:
        mean_load, design_load = args.profiles[summer]
    else:
        mean_load = hourly_load(args.monthly_kwh / DAYS_PER_MONTH, args)
        design_load = None
    dr = demand_rate(args)
    cmax = args.max_charge_w * args.inverters / 1000
    dmax = args.max_discharge_w * args.inverters / 1000
    daily = sum(mean_load)
    worst = max(daily, sum(design_load)) if design_load else daily
    cap_max = worst / (1 - args.min_soc)
    bundle = (mean_load, design_load, prices, args.efficiency, args.min_soc,
              args.periods, cmax, dmax, dr)
    jobs = args.jobs if args.jobs and args.jobs > 0 else (os.cpu_count() or 1)
    G = args.cap_grid

    # Coarse sweep over the whole feasible range, then a fine sweep bracketing
    # the knee for ~kWh precision.
    coarse = list(np.linspace(2.0, cap_max, G))
    cbills = _cap_sweep(bundle, coarse, args.pop, args.gen, jobs, args.cap_restarts, args.seed)
    curve = list(zip(coarse, cbills))
    b_star = min(cbills)
    k = next(i for i, b in enumerate(cbills) if b <= b_star + args.savings_tol)
    left = coarse[k - 1] if k > 0 else max(1.0, coarse[0] * 0.3)
    fine = list(np.linspace(left, coarse[k], G))
    fbills = _cap_sweep(bundle, fine, args.pop, args.gen, jobs, args.cap_restarts, args.seed + 31)
    curve = sorted(curve + list(zip(fine, fbills)))
    b_star = min(b for _, b in curve)
    cap = next(c for c, b in curve if b <= b_star + args.savings_tol)
    return cap, curve


def solve_moo(cap_kwh, summer, args):
    """Optimize the bill at a FIXED capacity (cap_kwh) with PSO and return
    (settings, flows, socs, load, prices, dem, chgs, cap). (find-min-cap is
    handled separately by find_min_capacity, which sweeps this over capacity.)"""
    prices = hourly_prices(summer, args)
    if args.profiles:
        load, peak_load = args.profiles[summer]
    else:
        load = hourly_load(args.monthly_kwh / DAYS_PER_MONTH, args)
        peak_load = None
    dr = demand_rate(args)
    eta = args.efficiency
    cmax = args.max_charge_w * args.inverters / 1000
    dmax = args.max_discharge_w * args.inverters / 1000
    N = args.periods
    cap = float(cap_kwh)

    problem = BatteryProblem(
        load, peak_load, prices, eta, args.min_soc, cap, cap, N, cmax, dmax, dr,
    )

    jobs = args.jobs if args.jobs and args.jobs > 0 else (os.cpu_count() or 1)
    # Default islands to the core count but cap at 8: the greedy sim is
    # memory-bandwidth-bound, so effective parallel width saturates around
    # there and more islands just oversubscribe (extra wall-time, no quality
    # gain). An explicit --islands N overrides the cap.
    islands = args.islands if args.islands and args.islands > 0 else min(os.cpu_count() or 1, 8)

    # Run `islands` independent PSO swarms across cores (numpy's elementwise sim
    # is single-threaded, so the cores would otherwise sit idle) and take the
    # best -- PSO is stochastic, so best-of-N improves robustness.
    if islands == 1:
        runs = [_run_pso(problem, args.pop, args.gen, args.seed)]
    else:
        runs = Parallel(n_jobs=min(jobs, islands))(
            delayed(_run_pso)(problem, args.pop, args.gen, args.seed + i)
            for i in range(islands)
        )
    _, x = min(runs, key=lambda r: r[0])
    cap, floor, prog = problem.cap_floor_prog(x)

    settings = params_to_settings(prog, N, cmax, dmax, cap, floor)
    mflows, socs, mpeak = simulate(load, settings, eta, cap, floor)
    peak = mpeak
    if peak_load is not None:
        _, _, dpeak = simulate(peak_load, settings, eta, cap, floor)
        peak = max(peak, dpeak)
    bounds = sorted({0} | {int(round(b)) % HOURS for b in prog[: N - 1]})
    chgs = [h in bounds for h in range(HOURS)]
    result = (settings, mflows, socs, load, prices, peak, chgs, cap)
    return result, []


def main():
    p = argparse.ArgumentParser(
        description="Single-objective (PSO) optimizer for inverter battery "
        "time-period settings."
    )
    p.add_argument("battery_kwh", nargs="*", type=float, help="battery size(s) in kWh")
    p.add_argument(
        "--find-min-cap",
        action="store_true",
        help="also find the smallest battery achieving the maximal savings "
        "(sweeps capacity and solves at each; see --savings-tol)",
    )
    p.add_argument("--tariffs", metavar="FILE", default=DEFAULT_TARIFFS)
    p.add_argument("--plan", default="overnight_advantage")
    p.add_argument("--monthly-kwh", type=float, default=6000)
    p.add_argument("--peak-frac", type=float, default=0.075)
    p.add_argument("--peak-demand-kw", type=float, default=22.0)
    p.add_argument("--spike-hours", type=int, default=2)
    p.add_argument("--spike-hour", type=int, default=17)
    p.add_argument("--load-csv", metavar="FILE")
    p.add_argument("--from", dest="from_month", metavar="YYYY-MM")
    p.add_argument("--to", dest="to_month", metavar="YYYY-MM")
    p.add_argument("--efficiency", type=float, default=0.90)
    p.add_argument("--min-soc", type=float, default=0.20)
    p.add_argument("--inverters", type=int, default=3)
    p.add_argument("--max-charge-w", type=float, default=10000)
    p.add_argument("--max-discharge-w", type=float, default=10000)
    p.add_argument("--periods", type=int, default=6)
    p.add_argument("--season", choices=["both", "summer", "other"], default="both")
    p.add_argument("--no-riders", action="store_true")
    p.add_argument("--out-of-city", action="store_true")
    p.add_argument(
        "--pop", type=int, default=160, help="PSO swarm size (default 160)"
    )
    p.add_argument(
        "--gen", type=int, default=250, help="PSO generations per island (default 250)"
    )
    p.add_argument(
        "--islands", type=int, default=-1,
        help="independent PSO searches run in parallel, best taken "
        "(default -1 = one per CPU core, capped at 8 since the sim is "
        "memory-bandwidth-bound); best-of-N improves robustness and lets each "
        "use fewer generations",
    )
    p.add_argument(
        "--jobs", type=int, default=-1,
        help="parallel worker processes (joblib); -1 uses all cores (default)",
    )
    p.add_argument(
        "--savings-tol", type=float, default=3.0,
        help="find-min-cap: report the smallest capacity whose monthly bill is "
        "within this many $/month of the best achievable (the savings 'knee'). "
        "Default 3.0; raise to ignore tiny diminishing returns, lower to chase "
        "the exact minimum",
    )
    p.add_argument(
        "--cap-grid", type=int, default=12,
        help="find-min-cap: capacities sampled per sweep pass (coarse, then a "
        "fine pass bracketing the knee). Default 12",
    )
    p.add_argument(
        "--cap-restarts", type=int, default=3,
        help="find-min-cap: independent runs per sampled capacity, best taken "
        "(reduces per-point heuristic noise). Default 3",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("-v", "--verbose", action="store_true", help="hour-by-hour schedule")
    args = p.parse_args()
    if not args.battery_kwh and not args.find_min_cap:
        p.error("provide battery size(s) and/or --find-min-cap")
    args.t = load_tariffs(args.tariffs)
    if args.plan not in args.t.plans:
        p.error(
            f"unknown plan '{args.plan}'; {args.tariffs} defines: "
            + ", ".join(sorted(args.t.plans))
        )

    print(
        f"Plan: {args.t.plans[args.plan]['title']}  (PSO swarm={args.pop} "
        f"gen={args.gen}; riders {'EXCLUDED' if args.no_riders else 'included'})"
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
                f"  {args.t.season_label(s)}: mean {sum(mean):.1f} kWh/day, "
                f"design-day peak {max(peak):.1f} kW"
            )

    caps = list(args.battery_kwh)
    if args.find_min_cap:
        need = {}
        for s in seasons:
            cap, curve = find_min_capacity(s, args)
            need[s] = cap
            print(
                f"\n{args.t.season_label(s)}: smallest capacity within "
                f"${args.savings_tol:g}/mo of max savings = {cap:.1f} kWh"
            )
            print(f"    {'cap kWh':>10}{'energy+demand $/mo':>20}")
            b_star = min(b for _, b in curve)
            for c, b in curve:
                mark = "  <- knee" if abs(c - cap) < 1e-9 else (
                    "  (plateau)" if b <= b_star + args.savings_tol else ""
                )
                print(f"    {c:>10.1f}{b:>20.2f}{mark}")
        # Round up so the reported size never falls short of the savings.
        best = math.ceil(max(need.values()) * 100) / 100
        per = ", ".join(
            f"{args.t.season_label(s)} needs {c:.1f} kWh" for s, c in need.items()
        )
        note = f" ({per})" if len(need) > 1 else ""
        print(f"\nSmallest capacity with maximal savings: {best:g} kWh{note}")
        caps.append(best)

    for cap in caps:
        print(
            f"\n{'=' * 66}\nBattery: {cap:g} kWh "
            f"({cap * (1 - args.min_soc):g} kWh usable)\n{'=' * 66}"
        )
        savings = {}
        for summer in seasons:
            result, _ = solve_moo(cap, summer, args)
            # result ends with cap (report takes cap_kwh first instead).
            savings[summer] = report(cap, summer, *result[:7], args)
        if len(seasons) == 2:
            annual = (
                savings[True] * args.t.summer_month_count
                + savings[False] * args.t.winter_month_count
            )
            print(f"\nEstimated annual savings vs no battery: ${annual:.0f}")


if __name__ == "__main__":
    main()
