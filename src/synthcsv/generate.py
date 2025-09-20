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

def synthesize(df: pd.DataFrame, n_rows: int, seed: int | None = None, numeric_jitter: float = 0.05, unique_cols: list[str] | None = None) -> pd.DataFrame:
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
    return out_df

def generate_csv(sample_csv: str, out_csv: str, n_rows: int = 1000, seed: int | None = None, numeric_jitter: float = 0.05, unique_cols: list[str] | None = None):
    df = pd.read_csv(sample_csv)
    out = synthesize(df, n_rows=n_rows, seed=seed, numeric_jitter=numeric_jitter, unique_cols=unique_cols)
    out.to_csv(out_csv, index=False)
