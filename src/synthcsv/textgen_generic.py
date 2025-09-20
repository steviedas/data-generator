from __future__ import annotations
from collections import defaultdict, Counter
import random
import re
from typing import List, Tuple, Dict, Optional

_SENT_SPLIT = re.compile(r'(?<=[.!?;])\s+')
_TOKEN_SPLIT = re.compile(r"(\w+|[^\w\s])", re.UNICODE)

def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_SPLIT.findall(text.strip()) if t and not t.isspace()]

def _detokenize(tokens: List[str]) -> str:
    out = []
    for i, tok in enumerate(tokens):
        if i > 0 and re.match(r"\w", tok) and re.match(r"\w", tokens[i-1]):
            out.append(" ")
        if i > 0 and tok in ["(", "["]:
            out.append(" ")
        if tok in [")", "]", ",", ".", ";", ":", "!", "?"]:
            pass
        out.append(tok)
        if tok in [",", ":", ";"]:
            out.append(" ")
    return "".join(out).strip()

def _sentence_split(s: str) -> List[str]:
    s = s.strip()
    if not s:
        return []
    return _SENT_SPLIT.split(s)

def build_markov_model(texts: List[str], order: int = 2, max_vocab: int = 20000):
    START = "<s>"
    END = "</s>"
    vocab_counter = Counter()
    sentences = []
    for line in texts:
        for sent in _sentence_split(str(line)):
            toks = _tokenize(sent.lower())
            if len(toks) == 0:
                continue
            vocab_counter.update(toks)
            sentences.append(toks)
    if not sentences:
        return None
    if len(vocab_counter) > max_vocab:
        keep = set(t for t,_ in vocab_counter.most_common(max_vocab))
    else:
        keep = set(vocab_counter.keys())

    def norm_token(t):
        return t if t in keep else "<unk>"

    transitions: Dict[Tuple[str,...], Counter] = defaultdict(Counter)
    starts: Counter = Counter()

    for toks in sentences:
        toks = [norm_token(t) for t in toks]
        start_state = tuple([START]*order)
        starts[start_state] += 1
        state = list(start_state)
        for tok in toks:
            transitions[tuple(state)][tok] += 1
            state = (state + [tok])[1:]
        transitions[tuple(state)][END] += 1

    model = {
        "order": order,
        "transitions": { " ".join(k): {w:c for w,c in v.items()} for k,v in transitions.items() },
        "starts": { " ".join(k): c for k,c in starts.items() },
        "vocab_size": len(keep),
    }
    return model

def _sample_from_counter(rng: random.Random, counter: Counter) -> str:
    total = sum(counter.values())
    r = rng.uniform(0, total)
    cum = 0.0
    for token, cnt in counter.items():
        cum += cnt
        if r <= cum:
            return token
    return next(iter(counter.keys()))

def generate_text(n: int, model: dict, seed: Optional[int] = None, sentences_per_cell: Optional[Tuple[int,int]] = (1,2)) -> List[str]:
    if not model:
        return [""]*n
    rng = random.Random(seed)
    order = model["order"]
    transitions = { tuple(k.split(" ")): Counter(v) for k,v in model["transitions"].items() }
    starts = Counter(model["starts"])
    START = "<s>"; END = "</s>"

    def gen_sentence():
        state = [START]*order
        toks = []
        while True:
            nxt_counter = transitions.get(tuple(state))
            if not nxt_counter:
                break
            tok = _sample_from_counter(rng, nxt_counter)
            if tok == END:
                break
            toks.append(tok)
            state = (state + [tok])[1:]
            if len(toks) > 60:
                break
        if toks:
            toks[0] = toks[0].capitalize()
        if toks and toks[-1] not in [".","!","?"]:
            toks.append(".")
        return _detokenize(toks)

    out = []
    lo, hi = sentences_per_cell if sentences_per_cell else (1,1)
    for _ in range(n):
        m = rng.randint(lo, hi)
        cells = [gen_sentence() for _ in range(m)]
        out.append(" ".join(cells))
    return out
