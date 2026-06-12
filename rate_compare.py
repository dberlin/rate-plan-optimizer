#!/usr/bin/env python3
"""Determine the best rate schedule for a battery.

Given a battery of X kWh, computes the annual bill on each rate plan in the
tariff file with the battery dispatched optimally FOR THAT PLAN, and reports
which plan is cheapest. A 0 kWh row is always included so the no-battery
winner is visible too.

All plan/rate/rider data comes from a YAML tariff file (--tariffs, default
tariffs.yaml: Georgia Power residential, June 2026 -- see that file for the
schema, sources, and plan details). TOU plans are dispatched by an LP;
a tiered_plan entry (like Georgia Power's Standard R-30) has no TOU spread,
so a battery cannot arbitrage it and it is billed directly with the battery
idle. Demand-charge plans bill the highest 60-minute grid draw of the month
in ANY hour, so overnight charging can set it: the LP co-optimizes energy
arbitrage against flattening the peak.

Load model. Real homes hit 20-25 kW coincident spikes (HVAC + oven + dryer)
even when average load is far lower, and demand charges bill the single
worst hour of the month. Two ways to capture that:

  --load-csv FILE   Dispatch against your actual hourly interval data --
                    either a CSV of "timestamp,kwh" rows or the XLSX that
                    Georgia Power's My Power Usage export produces (header
                    row; timestamp, kWh, temperature columns).
                    Each calendar month is one LP with a continuous SOC
                    trajectory across the whole month and the billed demand
                    taken over every hour, so the battery can only shave
                    what it can sustainably cover. This is the most honest
                    mode -- use it if you have the data.
  (default)         A synthetic profile: --monthly-kwh spread over the day
                    with --peak-frac of it in the on-peak window, plus a
                    daily spike block of --spike-hours hours (default 2,
                    starting at --spike-hour, default 17:00) at
                    --peak-demand-kw (default 22 kW). The spike repeats
                    every day and SOC is cyclic, so holding a demand target
                    means covering the spike EVERY day from one day's
                    charging, not borrowing energy from nowhere. Without
                    real data treat the ranking, not the dollars, as the
                    result.

Riders (fuel cost recovery -- flat or per-period TOU fuel schedules as the
tariff file specifies per plan -- DSM/ECCR percentages, municipal franchise
fee, basic service charge) are applied to every plan so totals approximate
real bills; --no-riders compares bare tariff rates instead. Off-peak
holidays are honored in CSV mode and ignored in synthetic mode (~2 days/yr
of slack in the TOU plans' favor).

The dispatch model is an idealized hourly LP (charge/discharge freely within
power limits, round-trip efficiency on charge, no export): unlike
optimize.py it does not model inverter period-setting limits. This answers
"which plan should I be on"; optimize.py answers "how do I program the
inverters" once a plan is chosen.

Usage:
    rate_compare.py 40                       # synthetic load, 40 kWh battery
    rate_compare.py 40 --peak-demand-kw 25   # spikier house
    rate_compare.py 0 96 --load-csv usage.csv
"""

import argparse
import os

import pyomo.environ as pyo

from tariffs import (
    DAYS_PER_MONTH,
    DEFAULT_TARIFFS,
    HOURS,
    filter_months,
    load_tariffs,
    read_load,
    synthetic_load,
)

WEEKDAYS_PER_MONTH = DAYS_PER_MONTH * 5 / 7
WEEKEND_DAYS_PER_MONTH = DAYS_PER_MONTH * 2 / 7

# The neos-* entries run the solver remotely on the NEOS server
# (https://neos-server.org): no local license needed, but NEOS_EMAIL must
# be set and every (plan, month) dispatch is a separate job submission --
# CSV mode submits dozens, so expect minutes, not seconds.
SOLVERS = {
    "highs": "appsi_highs",
    "gurobi": "appsi_gurobi",
    "cplex": "appsi_cplex",
    "neos-cplex": "cplex",
    "neos-xpress": "fico-xpress",
    "neos-mosek": "mosek",
    "ipopt": "ipopt", 
    "gdpopt": "gdpopt.ric", 
    "mindtpy": "mindtpy", 
    "mosek": "mosek", 
    "neos-cplex": "cplex", 
    "neos-xpress": "fico-xpress", 
    "neos-mosek": "mosek", 
}


def check_neos(solver_flag):
    if solver_flag.startswith("neos-") and not os.environ.get("NEOS_EMAIL"):
        raise SystemExit(
            "NEOS requires a contact email: export NEOS_EMAIL=you@example.com"
        )


def solve_dispatch(plan_key, slots, summer, cap, args):
    """Optimal dispatch over a sequence of (load_kw, rate, fuel, weight)
    hour slots with SOC continuous from slot to slot and cyclic overall,
    billed demand taken over every slot. Returns (energy $, fuel $,
    demand kW), all at base rates.

    Weights let the synthetic mode bill one representative day as many
    days; CSV mode passes weight 1 for every real hour, so the SOC
    trajectory runs through the entire month and the battery can only
    shave what it can sustainably refill."""
    t = args.t
    eta = args.efficiency
    floor = cap * args.min_soc
    cmax = args.max_charge_w * args.inverters / 1000
    dmax = args.max_discharge_w * args.inverters / 1000
    mult, fmult = t.rider_multipliers(args.no_riders, args.out_of_city)
    T = range(len(slots))

    m = pyo.ConcreteModel()
    m.c = pyo.Var(T, bounds=(0, cmax))  # grid->battery, kW
    m.d = pyo.Var(T, bounds=(0, dmax))  # battery->load, kW
    m.soc = pyo.Var(range(len(slots) + 1), bounds=(floor, cap))
    m.dem = pyo.Var(bounds=(0, None))  # billed demand, kW
    grid = lambda s: slots[s][0] - m.d[s] + m.c[s]

    m.cons = pyo.ConstraintList()
    for s in T:
        m.cons.add(m.d[s] <= slots[s][0])  # no export
        m.cons.add(m.soc[s + 1] == m.soc[s] + eta * m.c[s] - m.d[s])
        m.cons.add(m.dem >= grid(s))
    m.cons.add(m.soc[len(slots)] == m.soc[0])

    energy = sum(slots[s][3] * grid(s) * slots[s][1] for s in T)
    fueld = sum(slots[s][3] * grid(s) * slots[s][2] for s in T)
    demand_rate = t.plans[plan_key]["demand"]
    m.obj = pyo.Objective(
        expr=energy * mult + fueld * fmult + m.dem * demand_rate * mult
    )
    if args.solver.startswith("neos-"):
        res = pyo.SolverManagerFactory("neos").solve(
            m, opt=SOLVERS[args.solver], tee=args.stream_solver
        )
    else:
        res = pyo.SolverFactory(SOLVERS[args.solver]).solve(m, tee=args.stream_solver)
    tc = res.solver.termination_condition
    if tc != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"solver returned {tc} ({cap} kWh, summer={summer})")
    return pyo.value(energy), pyo.value(fueld), pyo.value(m.dem)


def synthetic_slots(plan_key, summer, args):
    """One weekday + one weekend day, weighted to a month. The two days
    share the demand variable and each day's SOC is cyclic (the days are
    chained, and weights only affect billing, not the SOC physics)."""
    t = args.t
    daily = args.monthly_kwh / DAYS_PER_MONTH
    load = synthetic_load(
        t,
        daily,
        args.peak_frac,
        args.peak_demand_kw,
        args.spike_hours,
        args.spike_hour,
    )
    slots = []
    for weekday, weight in (
        (True, WEEKDAYS_PER_MONTH),
        (False, WEEKEND_DAYS_PER_MONTH),
    ):
        rates = t.hourly_rates(plan_key, summer, weekday)
        slots += [(load[h], *rates[h], weight) for h in range(HOURS)]
    return slots


def csv_slots(plan_key, hours, month, args):
    t = args.t
    slots = []
    for ts, kwh in hours:
        weekday = ts.weekday() < 5 and not t.offpeak_holiday(ts.date())
        rate, fuel = t.hourly_rates(plan_key, t.is_summer(month), weekday)[ts.hour]
        slots.append((kwh, rate, fuel, 1.0))
    return slots


def monthly_bill(energy, fuel_dollars, demand_kw, demand_rate, args, days):
    mult, fmult = args.t.rider_multipliers(args.no_riders, args.out_of_city)
    base = energy + demand_kw * demand_rate + args.t.basic_per_day * days
    return base * mult + fuel_dollars * fmult


def annual_costs_synthetic(cap, args):
    """{plan title: (summer $/mo, winter $/mo, annual $, demand note)}."""
    t = args.t
    out = {}
    if t.tiered:
        for summer in (True, False):
            e = t.tiered_month(summer, args.monthly_kwh)
            fd = args.monthly_kwh * t.fuel_flat[summer]
            b = monthly_bill(e, fd, 0, 0, args, DAYS_PER_MONTH)
            out.setdefault(t.tiered["title"], {})[summer] = (b, None)
    for key, plan in t.plans.items():
        for summer in (True, False):
            slots = synthetic_slots(key, summer, args)
            e, fd, d = solve_dispatch(key, slots, summer, cap, args)
            b = monthly_bill(e, fd, d, plan["demand"], args, DAYS_PER_MONTH)
            out.setdefault(plan["title"], {})[summer] = (
                b,
                d if plan["demand"] else None,
            )
    return {
        name: (
            v[True][0],
            v[False][0],
            t.summer_month_count * v[True][0] + t.winter_month_count * v[False][0],
            {s: v[s][1] for s in v} if v[True][1] is not None else None,
        )
        for name, v in out.items()
    }


def annual_costs_csv(cap, months, args):
    """Same shape as the synthetic version, but each calendar month in the
    data is one LP over its actual hours. Multi-year data is normalized:
    bills are averaged per calendar month across years, and 'annual' is the
    sum of those twelve averages."""
    t = args.t
    titles = ([t.tiered["title"]] if t.tiered else []) + [
        p["title"] for p in t.plans.values()
    ]
    bills = {name: {} for name in titles}
    demands = {name: {True: [], False: []} for name in titles}
    for (year, month), hours in months.items():
        summer = t.is_summer(month)
        days = len({ts.date() for ts, _ in hours})
        total_kwh = sum(k for _, k in hours)
        if t.tiered:
            e = t.tiered_month(summer, total_kwh)
            bills[t.tiered["title"]][(year, month)] = monthly_bill(
                e, total_kwh * t.fuel_flat[summer], 0, 0, args, days
            )
        for key, plan in t.plans.items():
            slots = csv_slots(key, hours, month, args)
            e, fd, d = solve_dispatch(key, slots, summer, cap, args)
            bills[plan["title"]][(year, month)] = monthly_bill(
                e, fd, d, plan["demand"], args, days
            )
            if plan["demand"]:
                demands[plan["title"]][summer].append(d)
    has_demand = {p["title"]: bool(p["demand"]) for p in t.plans.values()}
    out = {}
    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0
    for name, b in bills.items():
        by_cal = {}
        for (year, mo), v in b.items():
            by_cal.setdefault(mo, []).append(v)
        cal_avg = {mo: avg(vs) for mo, vs in by_cal.items()}
        dem = None
        if has_demand.get(name):
            dem = {s: max(demands[name][s], default=0.0) for s in (True, False)}
        out[name] = (
            avg([v for mo, v in cal_avg.items() if t.is_summer(mo)]),
            avg([v for mo, v in cal_avg.items() if not t.is_summer(mo)]),
            sum(cal_avg.values()),
            dem,
        )
    return out


def main():
    p = argparse.ArgumentParser(
        description="Find the cheapest rate schedule for a given battery size."
    )
    p.add_argument(
        "battery_kwh",
        nargs="+",
        type=float,
        help="battery size(s) in kWh to compare rate schedules for",
    )
    p.add_argument(
        "--tariffs",
        metavar="FILE",
        default=DEFAULT_TARIFFS,
        help="tariff YAML file (default: tariffs.yaml next to the scripts)",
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
        help="real max household demand, hit daily in the synthetic profile "
        "(default 22; ignored with --load-csv)",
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
        help="start hour of the daily spike (default 17:00, inside the "
        "on-peak window: the conservative case)",
    )
    p.add_argument(
        "--load-csv",
        metavar="FILE",
        help="hourly interval data: CSV ('timestamp,kwh' rows) or the XLSX "
        "from Georgia Power's My Power Usage export (timestamp/kWh/temp "
        "columns); replaces the synthetic profile entirely",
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
        help="number of inverters (default 3)",
    )
    p.add_argument("--max-charge-w", type=float, default=10000)
    p.add_argument("--max-discharge-w", type=float, default=10000)
    p.add_argument(
        "--solver",
        choices=sorted(SOLVERS),
        default="highs",
        help="LP solver (default highs; neos-* run remotely on NEOS and "
        "need NEOS_EMAIL set)",
    )
    p.add_argument(
        "--stream-solver",
        action="store_true",
        help="stream solver log output (tee=True)",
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
        help="compare bare tariff rates without fuel/DSM/ECCR/franchise",
    )
    p.add_argument(
        "--out-of-city",
        action="store_true",
        help="use the outside-city-limits municipal franchise fee",
    )
    args = p.parse_args()
    check_neos(args.solver)
    args.t = load_tariffs(args.tariffs)

    months = None
    if args.load_csv:
        months = filter_months(read_load(args.load_csv), args.from_month, args.to_month)
        kwh = sum(k for hours in months.values() for _, k in hours)
        keys = sorted(months)
        print(
            f"Load: {args.load_csv}, {len(months)} month(s) "
            f"{keys[0][0]}-{keys[0][1]:02d} .. {keys[-1][0]}-{keys[-1][1]:02d}, "
            f"{kwh:.0f} kWh total"
        )
        missing = set(range(1, 13)) - {m for _, m in keys}
        if missing:
            print(
                "NOTE: no data for calendar month(s) "
                + ", ".join(str(m) for m in sorted(missing))
                + "; 'Annual $' omits them."
            )
    else:
        print(
            f"Synthetic load: {args.monthly_kwh:.0f} kWh/month, "
            f"{100 * args.peak_frac:.1f}% during the on-peak window, daily "
            f"{args.peak_demand_kw:g} kW spike "
            f"{args.spike_hour:02d}:00-"
            f"{(args.spike_hour + args.spike_hours) % 24:02d}:00"
        )
    print(
        f"Tariffs: {args.tariffs}   "
        f"Riders {'EXCLUDED' if args.no_riders else 'included'}"
    )

    caps = [0.0] + [c for c in args.battery_kwh if c != 0]
    best_baseline = None
    for cap in caps:
        if months is not None:
            costs = annual_costs_csv(cap, months, args)
        else:
            costs = annual_costs_synthetic(cap, args)
        label = "No battery" if cap == 0 else f"Battery: {cap:g} kWh"
        print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
        print(f"{'Plan':<34}{'Summer $/mo':>12}{'Winter $/mo':>12}{'Annual $':>11}")
        for name, (s, w, annual, dem) in sorted(costs.items(), key=lambda kv: kv[1][2]):
            note = (
                f"  (billed demand {dem[True]:.1f} kW summer, {dem[False]:.1f} winter)"
                if dem
                else ""
            )
            print(f"{name:<34}{s:>12.2f}{w:>12.2f}{annual:>11.0f}{note}")
        winner, (_, _, annual, _) = min(costs.items(), key=lambda kv: kv[1][2])
        if cap == 0:
            best_baseline = annual
            print(f"Best without battery: {winner}  (${annual:.0f}/yr)")
        else:
            print(
                f"Best with {cap:g} kWh: {winner}  (${annual:.0f}/yr, "
                f"saves ${best_baseline - annual:.0f}/yr vs best no-battery plan)"
            )


if __name__ == "__main__":
    main()
