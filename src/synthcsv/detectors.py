\
import re

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_RE = re.compile(r"^\+?[0-9\-\s\(\)]{7,}$")
# naive UK-ish postcode (loose)
POSTCODE_RE = re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}$", re.I)

def is_email(s: str) -> bool:
    return bool(EMAIL_RE.match(s.strip())) if isinstance(s, str) else False

def is_phone(s: str) -> bool:
    return bool(PHONE_RE.match(s.strip())) if isinstance(s, str) else False

def looks_like_name(s: str) -> bool:
    """Very naive name detector: 2+ tokens, capitalized first letters."""
    if not isinstance(s, str):
        return False
    toks = s.strip().split()
    if len(toks) < 2 or len(toks) > 4:
        return False
    caps = sum(1 for t in toks if t[:1].isupper())
    return caps >= max(2, len(toks) - 1)

def is_postcode(s: str) -> bool:
    return bool(POSTCODE_RE.match(s.strip())) if isinstance(s, str) else False
