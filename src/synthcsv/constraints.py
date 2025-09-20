\
from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Optional

class ConstraintError(Exception):
    pass

# Schema:
# {
#   "columns": {
#       "age": {"range": {"min": 0, "max": 120}, "unique": false},
#       "postcode": {"regex": "^[A-Z]{1,2}\\d[A-Z\\d]?\\s*\\d[A-Z]{2}$"},
#       "email": {"unique": true}
#   },
#   "composite_unique": [["first_name","last_name","dob"]],
#   "modes": {"numeric_range": "clip|resample"}  # optional, defaults to "clip"
# }
#
# Notes:
# - We intentionally keep this DSL minimal & explicit.
# - "range" may specify min and/or max. We handle ints and floats.
# - "regex" applies to string-like columns. If value doesn't match, we resample (if we have observed values)
#   or attempt to minimally fix by retry_callback if provided by generator.
# - Uniqueness: handled after initial sampling; we either mutate slightly or resample duplicates.
#
# This module provides:
#   load_constraints(path) -> dict
#   validate_constraints(schema, df_columns) -> None (raises on error)
#   get_column_constraints(schema, col) -> dict
#   get_composite_uniques(schema) -> list[list[str]]
#   get_mode(schema, key, default) -> str

def load_constraints(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ConstraintError(f"Failed to parse constraints JSON: {e}") from e

def validate_constraints(schema: Dict[str, Any], df_columns: List[str]) -> None:
    if schema is None:
        return
    columns = schema.get("columns", {})
    for col, c in columns.items():
        if col not in df_columns:
            raise ConstraintError(f"Constraint refers to unknown column: {col}")
        if "range" in c:
            rng = c["range"]
            if not isinstance(rng, dict):
                raise ConstraintError(f"{col}.range must be an object")
            mn = rng.get("min", None); mx = rng.get("max", None)
            if mn is None and mx is None:
                raise ConstraintError(f"{col}.range must specify min and/or max")
            if (mn is not None and not isinstance(mn, (int, float))) or (mx is not None and not isinstance(mx, (int, float))):
                raise ConstraintError(f"{col}.range values must be numeric")
        if "regex" in c:
            try:
                re.compile(c["regex"])
            except re.error as e:
                raise ConstraintError(f"{col}.regex invalid: {e}")
        if "unique" in c and not isinstance(c["unique"], bool):
            raise ConstraintError(f"{col}.unique must be boolean")
    comp = schema.get("composite_unique", [])
    if not isinstance(comp, list):
        raise ConstraintError("composite_unique must be a list of string lists")
    for g in comp:
        if not isinstance(g, list) or not all(isinstance(x, str) for x in g):
            raise ConstraintError("Each composite_unique item must be a list of column names")
        for col in g:
            if col not in df_columns:
                raise ConstraintError(f"composite_unique refers to unknown column: {col}")

def get_column_constraints(schema: Optional[Dict[str, Any]], col: str) -> Dict[str, Any]:
    if not schema:
        return {}
    return schema.get("columns", {}).get(col, {})

def get_composite_uniques(schema: Optional[Dict[str, Any]]) -> List[List[str]]:
    if not schema:
        return []
    return schema.get("composite_unique", [])

def get_mode(schema: Optional[Dict[str, Any]], key: str, default: str) -> str:
    if not schema:
        return default
    return schema.get("modes", {}).get(key, default)
