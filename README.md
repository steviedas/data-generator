# synthcsv

A Python tool to **profile a sample CSV** and **generate synthetic rows** that mimic types, missingness, categories, and basic distributions — with a **constraint language** and **domain-agnostic free-text** generation.

## Install
```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## CLI
```bash
# profile
synthcsv profile sample.csv -o profile.json

# generate with constraints + free-text (Markov)
synthcsv generate sample.csv -n 10000 -o out.csv --seed 42 --constraints constraints.json
```

## Constraint Language
```json
{
  "columns": {
    "id":       { "unique": true, "range": { "min": 1 } },
    "age":      { "range": { "min": 0, "max": 120 } },
    "email":    { "unique": true, "regex": "^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$" },
    "notes":    { "text": { "mode": "markov", "order": 2 } }
  },
  "composite_unique": [["first_name", "last_name", "dob"]],
  "modes": { "numeric_range": "clip" }
}
```

- **range**: clip numeric values into `[min, max]` (future: resample mode)
- **regex**: enforce pattern; resample from observed matches else set NA
- **unique**: enforce column uniqueness (best-effort mutation)
- **composite_unique**: tuple-level uniqueness
- **text.mode = "markov"**: learn a Markov model from the column and generate similar text; `order` 1–4 (2–3 recommended).

## Domain-agnostic free‑text
Columns that look like longer, sentence-like strings are tagged `free_text` automatically, or you can force Markov via constraints per-column.
