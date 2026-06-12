#!/usr/bin/env python3
"""Shared tariff schema and interval-data handling for optimize.py and
rate_compare.py.

All plan/rate/rider numbers live in a YAML file (default: tariffs.yaml next
to this module) so other utilities' tariffs can be modeled without touching
code -- see tariffs.yaml for the documented schema and the Georgia Power
data sources. This module owns:

  * Tariffs: the parsed YAML plus the rate/billing helpers both programs
    share (hourly energy+fuel rates, rider multipliers, tiered-plan
    billing, season/holiday calendar).
  * Interval-data handling: parsing Georgia Power's My Power Usage XLSX or
    a plain 'timestamp,kwh' CSV into per-month hourly series, --from/--to
    filtering, and per-season (mean day, worst day) profiles.
  * The synthetic load profile with its daily demand-spike block.
"""

import calendar
import csv
import datetime as dt
from pathlib import Path

import yaml

HOURS = 24
DAYS_PER_MONTH = 30.4375
DEFAULT_TARIFFS = str(Path(__file__).with_name("tariffs.yaml"))

TS_FORMATS = [
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%y %H:%M",
]


class Tariffs:
    """Tariff data plus the rate and billing helpers both programs share."""

    def __init__(self, data):
        self.summer_months = set(data["summer_months"])
        self.peak_hours = set(data["on_peak_hours"])
        self.super_hours = set(data.get("super_off_peak_hours", []))
        self.holidays = data.get("off_peak_holidays", [])
        riders = data["riders"]
        self.basic_per_day = riders["basic_per_day"]
        self.fuel_flat = {
            True: riders["fuel_flat"]["summer"],
            False: riders["fuel_flat"]["winter"],
        }
        self.dsm_pct = riders["dsm_pct"]
        self.eccr_pct = riders["eccr_pct"]
        self.franchise_pct = riders["franchise_pct"]
        self.plans = {}
        for key, plan in data["plans"].items():
            p = dict(plan)
            p.setdefault("title", key)
            p.setdefault("super_off_peak", None)
            p.setdefault("demand", 0.0)
            p.setdefault("fuel", None)
            self.plans[key] = p
        self.tiered = data.get("tiered_plan")
        self.summer_month_count = len(self.summer_months)
        self.winter_month_count = 12 - self.summer_month_count

    def is_summer(self, month):
        return month in self.summer_months

    def season_label(self, summer):
        abbr = calendar.month_abbr
        if summer:
            months = sorted(self.summer_months)
            return f"Summer ({abbr[months[0]]}-{abbr[months[-1]]})"
        start = max(self.summer_months) % 12 + 1
        end = (min(self.summer_months) - 2) % 12 + 1
        return f"Non-summer ({abbr[start]}-{abbr[end]})"

    def offpeak_holiday(self, d):
        """Days the tariffs bill off-peak despite being weekdays."""
        for holiday in self.holidays:
            if holiday == "labor-day":
                if d.month == 9 and d.weekday() == 0 and d.day <= 7:
                    return True
            else:
                month, day = (int(x) for x in holiday.split("-"))
                if d.month == month and d.day == day:
                    return True
        return False

    def rider_multipliers(self, no_riders, out_of_city):
        """(M, F): base-bill dollars scale by M, fuel dollars by F."""
        if no_riders:
            return 1.0, 0.0
        key = "out_of_city" if out_of_city else "in_city"
        fr = 1 + self.franchise_pct[key]
        return (1 + self.dsm_pct + self.eccr_pct) * fr, fr

    def hourly_rates(self, plan_key, summer, weekday):
        """(energy rate, fuel rate) $/kWh pairs for each hour of one day."""
        p = self.plans[plan_key]
        rates = []
        for h in range(HOURS):
            if p["super_off_peak"] is not None and h in self.super_hours:
                period = "super_off_peak"
            elif summer and weekday and h in self.peak_hours:
                period = "on_peak"
            else:
                period = "off_peak"
            fuel = p["fuel"][period] if p["fuel"] else self.fuel_flat[summer]
            rates.append((p[period], fuel))
        return rates

    def tiered_month(self, summer, kwh):
        """Monthly energy dollars at base rates on the tiered plan."""
        if summer:
            cost, left = 0.0, kwh
            for tier in self.tiered["summer_tiers"]:
                take = min(left, tier["kwh"]) if "kwh" in tier else left
                cost += take * tier["rate"]
                left -= take
            return cost
        return kwh * self.tiered["winter_rate"]


def load_tariffs(path):
    with open(path) as f:
        return Tariffs(yaml.safe_load(f))


def synthetic_load(t, daily_kwh, peak_frac, spike_kw, spike_len, spike_start):
    """Two-level daily profile (peak_frac of the energy in the on-peak
    window) plus a daily demand-spike block at spike_kw, energy-conserving
    (the other hours scale down to compensate)."""
    peak = daily_kwh * peak_frac / len(t.peak_hours)
    other = daily_kwh * (1 - peak_frac) / (HOURS - len(t.peak_hours))
    load = [peak if h in t.peak_hours else other for h in range(HOURS)]
    spike = [(spike_start + i) % HOURS for i in range(spike_len)]
    spike_kwh = sum(max(spike_kw, load[h]) for h in spike)
    rest_kwh = sum(load[h] for h in range(HOURS) if h not in spike)
    if spike_kwh >= daily_kwh:
        raise SystemExit(
            f"--peak-demand-kw {spike_kw} for {spike_len} hours exceeds "
            f"the whole day's energy ({daily_kwh:.1f} kWh)"
        )
    f = (daily_kwh - spike_kwh) / rest_kwh
    return [max(spike_kw, load[h]) if h in spike else f * load[h] for h in range(HOURS)]


def iter_load_rows(path):
    if path.lower().endswith((".xlsx", ".xlsm")):
        from openpyxl import load_workbook

        ws = load_workbook(path, read_only=True, data_only=True).active
        yield from ws.iter_rows(values_only=True)
    else:
        with open(path, newline="") as f:
            yield from csv.reader(f)


def parse_ts(cell):
    if isinstance(cell, dt.datetime):
        return cell
    if isinstance(cell, str):
        for fmt in TS_FORMATS:
            try:
                return dt.datetime.strptime(cell.strip(), fmt)
            except ValueError:
                pass
    return None


def read_load(path):
    """Parse hourly interval data into {(year, month): [(ts, kwh), ...]}.

    Accepts CSV or the XLSX that Georgia Power's My Power Usage export
    produces (header row; timestamp, kWh, temperature columns). The kWh
    column is located by header name; without a header, column 2 of 3+
    (so a trailing temperature column is not mistaken for usage), else the
    last column. Months with fewer than 28 days of data are dropped."""
    months = {}
    bad = 0
    kwh_col = None
    for row in iter_load_rows(path):
        row = list(row)
        if len(row) < 2:
            continue
        if kwh_col is None and parse_ts(row[0]) is None:
            # Header row: first cell is not a timestamp and a later column
            # is named kWh/usage. (Title rows like "My Power Usage" mention
            # usage in column 0 -- those are not headers.)
            named = [
                i
                for i, cell in enumerate(row[1:], 1)
                if isinstance(cell, str)
                and ("kwh" in cell.lower() or "usage" in cell.lower())
            ]
            if named:
                kwh_col = named[0]
                continue
        ts = parse_ts(row[0])
        col = kwh_col if kwh_col is not None else (1 if len(row) >= 3 else -1)
        try:
            kwh = float(row[col])
        except (TypeError, ValueError, IndexError):
            kwh = None
        if ts is None or kwh is None:
            bad += 1
            continue
        months.setdefault((ts.year, ts.month), []).append((ts, kwh))
    if not months:
        raise SystemExit(f"no parsable timestamp/kWh rows in {path}")
    if bad > 1:  # a title row or two is expected
        print(f"(skipped {bad} unparsable rows in {path})")
    full = {
        k: sorted(v)
        for k, v in sorted(months.items())
        if len({ts.date() for ts, _ in v}) >= 28
    }
    dropped = sorted(set(months) - set(full))
    if dropped:
        print(
            "(dropped partial months: "
            + ", ".join(f"{y}-{m:02d}" for y, m in dropped)
            + ")"
        )
    return full


def filter_months(months, from_month, to_month):
    """Apply --from/--to 'YYYY-MM' bounds to a read_load() result."""
    bound = lambda s: tuple(int(x) for x in s.split("-"))
    if from_month:
        months = {k: v for k, v in months.items() if k >= bound(from_month)}
    if to_month:
        months = {k: v for k, v in months.items() if k <= bound(to_month)}
    if not months:
        raise SystemExit("no months left after --from/--to filtering")
    return months


def seasonal_profiles(months, t, summer):
    """(mean_day, peak_day) 24-hour kW profiles for one season from real
    interval data: the hourly mean across all complete days, and the actual
    day containing the season's highest hourly draw -- the design day a
    fixed daily program must survive."""
    days = {}
    for (year, month), hours in months.items():
        if t.is_summer(month) != summer:
            continue
        for ts, kwh in hours:
            day = days.setdefault(ts.date(), {})
            day[ts.hour] = day.get(ts.hour, 0.0) + kwh
    full = [v for v in days.values() if len(v) == HOURS]
    if not full:
        raise SystemExit(
            f"no complete {t.season_label(summer)} days in the interval data"
        )
    mean = [sum(v[h] for v in full) / len(full) for h in range(HOURS)]
    worst = max(full, key=lambda v: max(v.values()))
    return mean, [worst[h] for h in range(HOURS)]
