from __future__ import annotations
import pandas as pd
import numpy as np
import json
import re
from dateutil import parser as dateparser
from .detectors import is_email, is_phone, looks_like_name, is_postcode

def _infer_col_type(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "unknown"
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        return "float"
    sample = s.sample(min(len(s), 50), random_state=42).astype(str)
    dates_parsed = 0
    for v in sample:
        try:
            dateparser.parse(v, dayfirst=True, yearfirst=False, fuzzy=False)
            dates_parsed += 1
        except Exception:
            pass
    if dates_parsed >= max(5, 0.6 * len(sample)):
        return "date"
    nunique = s.nunique(dropna=True)
    if nunique <= max(20, 0.05 * len(s)):
        return "categorical"
    return "string"

def _string_role(series: pd.Series) -> str | None:
    s = series.dropna().astype(str)
    if s.empty:
        return None
    sample = s.sample(min(100, len(s)), random_state=17)
    if sample.map(is_email).mean() > 0.7:
        return "email"
    if sample.map(is_phone).mean() > 0.7:
        return "phone"
    if sample.map(looks_like_name).mean() > 0.5:
        return "person_name"
    if sample.map(is_postcode).mean() > 0.5:
        return "postcode"
    return None

def _looks_like_free_text(series: pd.Series) -> bool:
    s = series.dropna().astype(str)
    if s.empty:
        return False
    sample = s.sample(min(200, len(s)), random_state=777)
    avg_len = sample.str.len().mean()
    punct = sample.str.contains(r"[.!?;]", regex=True).mean()
    words_per = sample.str.split().map(len).mean()
    return (avg_len > 20) and (punct > 0.2 or words_per >= 5)

def _weekday_dist(dts: pd.Series) -> list[float]:
    counts = dts.dt.weekday.value_counts().reindex(range(7), fill_value=0).sort_index()
    probs = counts / counts.sum() if counts.sum() > 0 else pd.Series([1/7]*7)
    return probs.tolist()

def profile_df(df: pd.DataFrame) -> dict:
    prof = {"columns": {}, "n_rows": int(len(df))}
    for col in df.columns:
        s = df[col]
        col_type = _infer_col_type(s)
        col_prof = {"type": col_type, "null_frac": float(s.isna().mean())}
        if col_type in ("int", "float"):
            sv = pd.to_numeric(s, errors="coerce")
            col_prof.update({
                "min": float(np.nanmin(sv)) if np.isfinite(np.nanmin(sv)) else None,
                "max": float(np.nanmax(sv)) if np.isfinite(np.nanmax(sv)) else None,
                "mean": float(np.nanmean(sv)) if np.isfinite(np.nanmean(sv)) else None,
                "std": float(np.nanstd(sv)) if np.isfinite(np.nanstd(sv)) else 0.0,
                "is_int": (col_type == "int"),
            })
        elif col_type == "bool":
            p_true = float(s.dropna().mean()) if s.dropna().isin([0,1]).all() else float((s.dropna()==True).mean())
            col_prof.update({"p_true": p_true})
        elif col_type == "categorical":
            freq = (s.astype(str).value_counts(normalize=True, dropna=True).head(200)).to_dict()
            col_prof.update({"freq": freq})
        elif col_type == "date":
            dts = pd.to_datetime(s, errors="coerce", dayfirst=True)
            dts = dts.dropna()
            if len(dts):
                col_prof.update({
                    "min": dts.min().isoformat(),
                    "max": dts.max().isoformat(),
                    "weekday_probs": _weekday_dist(dts),
                })
        elif col_type == "string":
            role = _string_role(s)
            if role is None and _looks_like_free_text(s):
                role = "free_text"
            lengths = s.dropna().astype(str).str.len()
            col_prof.update({
                "role": role,
                "min_len": int(lengths.min()) if len(lengths) else 0,
                "max_len": int(lengths.max()) if len(lengths) else 0,
                "mean_len": float(lengths.mean()) if len(lengths) else 0.0,
            })
        prof["columns"][col] = col_prof
    return prof

def profile_csv(path: str) -> dict:
    df = pd.read_csv(path)
    return profile_df(df)

def write_profile(profile: dict, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
