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

## Constraint Language (ranges, regex, uniqueness)

Provide a JSON file to constrain generated values:

```json
{
  "columns": {
    "id": { "unique": true, "range": { "min": 1 } },
    "age": { "range": { "min": 0, "max": 120 } },
    "email": { "unique": true, "regex": "^[^@\s]+@[^@\s]+\.[^@\s]+$" },
    "postcode": { "regex": "^[A-Z]{1,2}\\d[A-Z\\d]?\\s*\\d[A-Z]{2}$" }
  },
  "composite_unique": [["first_name", "last_name", "dob"]],
  "modes": { "numeric_range": "clip" }
}
```

- **range**: numeric min/max; values outside will be **clipped** (or set `"modes.numeric_range": "resample"` in future).
- **regex**: enforce a pattern on string columns. If a value doesn’t match, the generator **resamples** from observed values that do; if none exist, it sets `NA` (so you can detect issues).
- **unique**: ensure column uniqueness. Best‑effort mutation if duplicates arise (numbers `+1`, strings suffixed with `_`).  
- **composite_unique**: ensure uniqueness across a **tuple of columns**.

### CLI

```bash
synthcsv generate sample.csv -n 5000 -o out.csv \  --constraints constraints.json \  --unique-cols id  # optional: generator-level uniqueness
```

