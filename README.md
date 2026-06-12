# power-optimizer

Two programs, both for Georgia Power rate plans:

- A rate plan optimizer that finds cost-minimizing rate plan for a given
amount of battery power and usage.  

- A TOU programming optimizer that finds the exact settings to use for Sol-Ark inverter's
TOU programming to minimize the cost.  It can also find the minimium battery capacity that has the maximal savings 
for a given plan.

These programs support using real hourly data in either CSV format, or xlsx files from Georgia Power's My Power Usage site,
to do the optimization.
The calculations are based on full, correct plan data, including everything from franchise fees to fuel cost riders.


## Setup

```sh
uv sync
```

## Usage

```sh

uv run optimize.py 20            # one 20 kWh battery
uv run optimize.py --find-min-cap      # find minimum size that maximizes savings
uv run optimize.py 30 --peak-frac 0.10 --efficiency 0.85 -v
```

Key flags (see `--help` for all): `--monthly-kwh` (default 6000),
`--peak-frac` (share of usage during 14:00–19:00, default 0.075),
`--efficiency` (round-trip, default 0.90), `--min-soc` (default 0.20),
`--inverters` (default 3), `--max-charge-w` / `--max-discharge-w` (power
limits **per inverter**, default 10000 W), `--periods` (max programmable
time blocks, default 6), `-v` for an hour-by-hour table.

The rate plans are configured inside the solver itself.

There are `--inverters` (default 3) identical inverters sharing one settings
program, so the period table prints **per-inverter watts** (system total ÷ 3);
program every inverter with the same values. The `-v` hourly table shows
system totals.

