# synthcsv

A tiny Python tool to **profile a sample CSV** and **generate synthetic rows** that mimic types, missingness, categories, formats (emails/phones/names), date ranges, and basic value distributions.

> First cut: simple, column-independent samplers with format-aware string generation. Easy to extend with correlations later.

## Quickstart

```bash
# (optional) create venv
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -e .

# generate 10k synthetic rows from a sample
synthcsv generate sample.csv -n 10000 -o out.csv --seed 42

# just profile a CSV
synthcsv profile sample.csv -o profile.json
```

## What it preserves (v0.1)
- Column types (int/float/bool/categorical/string/date)
- Missingness rate per column
- For categoricals: frequency distribution
- For numerics: bootstrap + light jitter (configurable), bounds, integer handling
- For dates: range, weekday distribution
- For strings: detectors for emails, phones, person names; otherwise samples by length distribution with Faker fallback
- Optional uniqueness preservation for ID-like columns (best-effort)

## Roadmap
- Multi-CSV synthesis with referential integrity
- Correlations (Gaussian copula / conditional distributions)
- Constraint language (ranges, regex, uniqueness)
- Differential privacy knobs

## CLI
```text
synthcsv profile <csv> [-o profile.json]
synthcsv generate <csv> [-n ROWS] [-o out.csv] [--seed SEED] [--jitter NUMERIC_JITTER] [--unique-cols COL1,COL2]
```

## License
MIT
