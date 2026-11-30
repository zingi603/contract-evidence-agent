"""Check that every quote the agent gives really is in the contract.

This is plain code, not a second model call, so it can't be talked round. A quote passes only if
it appears word for word (ignoring differences in spaces, line breaks, curly quotes and dashes)
and is long enough to mean something: a three-word quote like "the Company shall" appears in
almost any contract, so it proves nothing.

If the agent says a clause exists but none of its quotes pass, the finding is downgraded to
"not supported". That makes guessing visible instead of letting it through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from contract_evidence_agent.corpus import Span
from contract_evidence_agent.schema import ClauseFinding

MIN_QUOTE_WORDS = 6

# A line holding only a page number ("6", "- 12 -", "Page 3 of 40"). Contracts converted from PDF
# have these in the middle of sentences, and a model quoting the sentence rightly leaves them out.
_PAGE_NUMBER_LINE = re.compile(
    r"(?im)^[ \t]*(?:-[ \t]*)?(?:page[ \t]+)?\d{1,4}(?:[ \t]+of[ \t]+\d{1,4})?(?:[ \t]*-)?[ \t]*$"
)


def _blank_page_numbers(text: str) -> str:
    """Replace page-number lines with spaces of the same length, so offsets don't move."""
    return _PAGE_NUMBER_LINE.sub(lambda m: " " * len(m.group()), text)


_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", " ": " "})


def _normalise(text: str) -> tuple[str, list[int]]:
    """Lower-case, unify punctuation, collapse whitespace. Also return, for each character of
    the normalised text, its index in the original, so a match maps back to real offsets."""
    out: list[str] = []
    index: list[int] = []
    prev_space = True
    for i, ch in enumerate(text.translate(_TRANSLATE).lower()):
        if ch.isspace():
            if prev_space:
                continue
            ch = " "
            prev_space = True
        else:
            prev_space = False
        out.append(ch)
        index.append(i)
    if out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


@dataclass
class CheckedQuote:
    text: str
    ok: bool
    reason: str
    span: Span | None = None


@dataclass
class VerifiedFinding:
    finding: ClauseFinding
    quotes: list[CheckedQuote]

    @property
    def supported(self) -> bool:
        return any(q.ok for q in self.quotes)

    @property
    def verdict(self) -> str:
        """What we report after checking: found, not found, or claimed without evidence."""
        if not self.finding.found:
            return "not_found"
        return "found" if self.supported else "unsupported"

    @property
    def spans(self) -> list[Span]:
        return [q.span for q in self.quotes if q.ok and q.span]


class QuoteChecker:
    def __init__(self, contract_text: str) -> None:
        self.norm, self.index = _normalise(_blank_page_numbers(contract_text))

    def check(self, quote: str) -> CheckedQuote:
        q, _ = _normalise(quote.strip().strip("\"'"))
        if len(q.split()) < MIN_QUOTE_WORDS:
            return CheckedQuote(quote, False, f"shorter than {MIN_QUOTE_WORDS} words")
        pos = self.norm.find(q)
        if pos < 0:
            return CheckedQuote(quote, False, "not in the contract")
        span = Span(self.index[pos], self.index[pos + len(q) - 1] + 1)
        return CheckedQuote(quote, True, "exact match", span)

    def verify(self, finding: ClauseFinding) -> VerifiedFinding:
        return VerifiedFinding(finding, [self.check(q) for q in finding.quotes])
