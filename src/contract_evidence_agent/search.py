"""BM25 keyword search over one contract's passages, in memory.

Why BM25 and no vector search: the agent searches one contract at a time, and contracts use
fixed legal wording ("assign", "change of control", "in no event shall ... be liable"). Keyword
search with inverse document frequency suits that, and the agent can rephrase and search again.
In Locum Assistant, switching from a ranking without IDF to BM25 moved keyword recall@5 from
0.46 to 0.85, and keyword-only matched hybrid on the dev set. Vector search can be added later
if the eval shows the agent missing clauses written in unusual words.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from contract_evidence_agent.corpus import Passage

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or shall that the this to "
    "under will with any such all".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class BM25Index:
    """Standard Okapi BM25 (k1=1.5, b=0.75), the usual defaults."""

    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(p.text)) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(passages)
        # +1 inside the log keeps IDF positive for words that appear in most passages
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        terms = tokenize(query)
        scored = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for t in terms:
                tf = doc.get(t)
                if not tf:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                score += self.idf[t] * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append((self.passages[i], score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
