\
from __future__ import annotations
import pandas as pd
import numpy as np
import json
import math
from faker import Faker
from dateutil import parser as dateparser
from datetime import datetime, timedelta
from .profile import profile_df
from .constraints import load_constraints, validate_constraints, get_column_constraints, get_composite_uniques, get_mode
import re

def _enforce_numeric_range(s: pd.Series, rng_def: dict, mode: str = "clip"):
    mn = rng_def.get("min", None); mx = rng_def.get("max", None)
    if mn is None and mx is None:
        return s
    sv = pd.to_numeric(s, errors="coerce")
    if mode == "clip":
        if mn is not None:
            sv = sv.where(sv.isna() | (sv >= mn), other=mn)
        if mx is not None:
            sv = sv.where(sv.isna() | (sv <= mx), other=mx)
        # cast back
        return sv.astype(s.dtype) if str(s.dtype).startswith(("Int", "Float")) else sv
    else:  # resample not implemented here; fallback to clip
        if mn is not None:
            sv = sv.where(sv.isna() | (sv >= mn), other=mn)
        if mx is not None:
            sv = sv.where(sv.isna() | (sv <= mx), other=mx)
        return sv

def _enforce_regex(s: pd.Series, pattern: str, observed: pd.Series) -> pd.Series:
    rx = re.compile(pattern)
    out = s.copy()
    mask_bad = s.notna() & (~s.astype(str).str.match(rx))
    if not mask_bad.any():
        return out
    # Try to fix by sampling from observed strings that match
    candidates = observed.dropna().astype(str)
    candidates = candidates[candidates.str.match(rx)]
    if len(candidates):
        repl = candidates.sample(n=int(mask_bad.sum()), replace=True, random_state=123).tolist()
        out.loc[mask_bad] = repl
    else:
        # If no matching observed, blank them as NA to avoid invalid synthetics
        out.loc[mask_bad] = pd.NA
    return out

def _enforce_uniqueness(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    # Best-effort: make duplicates unique by slight mutation; for numbers add +1, strings add suffix
    if not cols:
        return df
    seen = set()
    for i in range(len(df)):
        key = tuple(df.loc[i, c] for c in cols)
        if key in seen:
            for c in cols:
                v = df.loc[i, c]
                if pd.api.types.is_numeric_dtype(type(v)) or isinstance(v, (int, float, np.integer, np.floating)):
                    if pd.isna(v):
                        df.loc[i, c] = 0
                    else:
                        df.loc[i, c] = v + 1
                elif isinstance(v, str):
                    df.loc[i, c] = (v or "") + "_"
                else:
                    # fallback
                    df.loc[i, c] = (str(v) if v is not pd.NA else "") + "_"
            key = tuple(df.loc[i, c] for c in cols)
        seen.add(key)
    return df

def _apply_constraints(df: pd.DataFrame, sample_df: pd.DataFrame, constraints: dict) -> pd.DataFrame:
    if not constraints:
        return df
    # Column-level constraints
    modes_numeric = get_mode(constraints, "numeric_range", "clip")
    for col in df.columns:
        cc = get_column_constraints(constraints, col)
        if not cc:
            continue
        if "range" in cc:
            df[col] = _enforce_numeric_range(df[col], cc["range"], mode=modes_numeric)
        if "regex" in cc:
            df[col] = _enforce_regex(df[col].astype("object"), cc["regex"], observed=sample_df[col].astype("object"))
    # Column uniqueness
    single_uniques = [c for c, spec in (constraints.get("columns", {}) or {}).items() if spec.get("unique")]
    for col in single_uniques:
        df = _enforce_uniqueness(df, [col])
    # Composite uniqueness
    for group in get_composite_uniques(constraints):
        df = _enforce_uniqueness(df, group)
    return df


faker = Faker()

def _sample_missing(mask_prob: float, size: int, rng: np.random.Generator) -> np.ndarray:
    if mask_prob <= 0:
        return np.array([False]*size)
    return rng.random(size) < mask_prob

def _sample_numeric(col_prof: dict, size: int, rng: np.random.Generator, jitter_frac: float, observed: pd.Series):
    # bootstrap + light jitter for floats; integers sample from observed values
    missing = _sample_missing(col_prof.get("null_frac", 0.0), size, rng)
    result = np.empty(size, dtype=float)
    obs_clean = pd.to_numeric(observed, errors="coerce").dropna()
    if len(obs_clean) == 0:
        result[:] = np.nan
    else:
        idx = rng.integers(0, len(obs_clean), size=size)
        base = obs_clean.to_numpy()[idx].astype(float)
        if not col_prof.get("is_int", False):
            std = col_prof.get("std", 0.0) or 0.0
            if jitter_frac and std > 0:
                noise = rng.normal(loc=0.0, scale=jitter_frac * std, size=size)
                base = base + noise
            # clamp to observed min/max
            minv = col_prof.get("min", None); maxv = col_prof.get("max", None)
            if minv is not None:
                base = np.maximum(base, minv)
            if maxv is not None:
                base = np.minimum(base, maxv)
        result = base
        if col_prof.get("is_int", False):
            result = np.round(result).astype("Int64")
    result = pd.Series(result)
    result[missing] = pd.NA
    return result

def _sample_bool(col_prof: dict, size: int, rng: np.random.Generator):
    missing = _sample_missing(col_prof.get("null_frac", 0.0), size, rng)
    p_true = col_prof.get("p_true", 0.5)
    vals = rng.random(size) < p_true
    s = pd.Series(vals)
    s = s.astype("boolean")
    s[missing] = pd.NA
    return s

def _sample_categorical(col_prof: dict, size: int, rng: np.random.Generator):
    missing = _sample_missing(col_prof.get("null_frac", 0.0), size, rng)
    freq = col_prof.get("freq", {})
    if not freq:
        vals = pd.Series([pd.NA]*size)
    else:
        cats = list(freq.keys())
        probs = np.array([freq[c] for c in cats], dtype=float)
        probs = probs / probs.sum()
        choices = rng.choice(cats, size=size, p=probs)
        vals = pd.Series(choices, dtype="object")
    vals[missing] = pd.NA
    return vals

def _sample_date(col_prof: dict, size: int, rng: np.random.Generator, observed: pd.Series):
    missing = _sample_missing(col_prof.get("null_frac", 0.0), size, rng)
    min_s = col_prof.get("min"); max_s = col_prof.get("max")
    if not min_s or not max_s:
        # fallback: bootstrap observed parseable dates
        dts = pd.to_datetime(observed, errors="coerce", dayfirst=True).dropna()
        if len(dts) == 0:
            return pd.Series([pd.NaT]*size)
        idx = rng.integers(0, len(dts), size=size)
        vals = pd.Series(dts.to_numpy()[idx])
    else:
        min_dt = pd.Timestamp(min_s); max_dt = pd.Timestamp(max_s)
        span_days = max(1, (max_dt - min_dt).days)
        weekday_probs = np.array(col_prof.get("weekday_probs", [1/7]*7), dtype=float)
        weekday_probs = weekday_probs / weekday_probs.sum()
        vals = []
        for _ in range(size):
            # sample day offset until weekday matches prob
            while True:
                off = int(rng.integers(0, span_days + 1))
                d = min_dt + pd.Timedelta(days=off)
                if rng.random() < weekday_probs[int(d.weekday())]:
                    vals.append(d)
                    break
        vals = pd.Series(vals)
    vals = vals.dt.date
    vals = pd.to_datetime(vals)
    vals[missing] = pd.NaT
    return vals

def _rand_str_len(mean_len: float, min_len: int, max_len: int, rng: np.random.Generator) -> int:
    # sample around mean within [min,max]
    if max_len <= 0:
        return 0
    sd = max(1.0, 0.25 * (max_len - min_len))
    v = int(round(rng.normal(loc=max(mean_len, min_len), scale=sd)))
    return max(min_len, min(max_len, v))

def _sample_string(col_prof: dict, size: int, rng: np.random.Generator, observed: pd.Series):
    missing = _sample_missing(col_prof.get("null_frac", 0.0), size, rng)
    role = col_prof.get("role")
    min_len = int(col_prof.get("min_len", 1))
    max_len = int(col_prof.get("max_len", 16))
    mean_len = float(col_prof.get("mean_len", (min_len + max_len)/2))
    vals = []
    if role == "email":
        # use Faker domains & names
        for _ in range(size):
            vals.append(faker.email())
    elif role == "phone":
        for _ in range(size):
            vals.append(faker.phone_number())
    elif role == "person_name":
        for _ in range(size):
            vals.append(faker.name())
    elif role == "postcode":
        for _ in range(size):
            vals.append(faker.postcode())
    else:
        # sample existing with 70% prob, otherwise synthesize by words to match length-ish
        obs = observed.dropna().astype(str)
        for _ in range(size):
            if len(obs) and rng.random() < 0.7:
                vals.append(obs.iloc[int(rng.integers(0, len(obs)))])

            else:
                target_len = _rand_str_len(mean_len, min_len, max_len, rng)
                s = faker.sentence(nb_words=max(1, target_len // 6)).strip(".")
                if len(s) < target_len:
                    s += " " + faker.word()
                vals.append(s[:target_len])
    s = pd.Series(vals, dtype="object")
    s[missing] = pd.NA
    return s

def _ensure_uniqueness(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if not cols:
        return df
    seen = set()
    for i in range(len(df)):
        key = tuple(df.loc[i, c] for c in cols)
        if key in seen:
            # mutate slightly
            for c in cols:
                v = df.loc[i, c]
                if pd.api.types.is_integer_dtype(type(v)) or isinstance(v, (int, float, np.integer, np.floating)):
                    df.loc[i, c] = v + 1
                elif isinstance(v, str):
                    df.loc[i, c] = v + "_"
            key = tuple(df.loc[i, c] for c in cols)
        seen.add(key)
    return df

def synthesize(df: pd.DataFrame, n_rows: int, seed: int | None = None, numeric_jitter: float = 0.05, unique_cols: list[str] | None = None, constraints: dict | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prof = profile_df(df)
    out_cols = {}
    for col, col_prof in prof["columns"].items():
        col_type = col_prof["type"]
        s_obs = df[col]
        if col_type in ("int", "float"):
            out_cols[col] = _sample_numeric(col_prof, n_rows, rng, jitter_frac=numeric_jitter, observed=s_obs)
            if col_prof.get("is_int", False):
                out_cols[col] = out_cols[col].astype("Int64")
        elif col_type == "bool":
            out_cols[col] = _sample_bool(col_prof, n_rows, rng)
        elif col_type == "categorical":
            out_cols[col] = _sample_categorical(col_prof, n_rows, rng)
        elif col_type == "date":
            out_cols[col] = _sample_date(col_prof, n_rows, rng, observed=s_obs)
        elif col_type == "string":
            out_cols[col] = _sample_string(col_prof, n_rows, rng, observed=s_obs)
        else:
            # unknown -> nulls
            out_cols[col] = pd.Series([pd.NA] * n_rows)
    out_df = pd.DataFrame(out_cols)
    if unique_cols:
        out_df = _ensure_uniqueness(out_df, unique_cols)
    if constraints:
        out_df = _apply_constraints(out_df, df, constraints)
    return out_df

def generate_csv(sample_csv: str, out_csv: str, n_rows: int = 1000, seed: int | None = None, numeric_jitter: float = 0.05, unique_cols: list[str] | None = None, constraints_path: str | None = None):
    df = pd.read_csv(sample_csv)
    constraints = load_constraints(constraints_path) if constraints_path else None
    if constraints is not None:
        validate_constraints(constraints, list(df.columns))
    out = synthesize(df, n_rows=n_rows, seed=seed, numeric_jitter=numeric_jitter, unique_cols=unique_cols, constraints=constraints)
    out.to_csv(out_csv, index=False)
