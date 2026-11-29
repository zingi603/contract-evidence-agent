"""Load CUAD contracts and split each one into numbered passages.

CUAD (Contract Understanding Atticus Dataset) is 510 commercial contracts filed with the US SEC.
Lawyers marked the text that answers 41 questions, one per clause type, such as "Governing Law"
or "Cap On Liability". Each marked answer is a span of characters in the contract, so we can
check whether the agent quoted the same part of the contract a lawyer did.

The download is not committed: run `contract-agent download` first.
"""

from __future__ import annotations

import io
import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

CUAD_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
DATA_DIR = Path("data")
CUAD_FILE = DATA_DIR / "CUADv1.json"
TEST_FILE = DATA_DIR / "test.json"  # CUAD's own test split: same contracts, listed separately

# Target passage size in characters (roughly a third of a printed page). Small enough that a
# search result points at one clause, big enough that a clause is rarely cut in half.
PASSAGE_CHARS = 1200


@dataclass(frozen=True)
class Span:
    start: int
    end: int

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class Passage:
    id: int
    start: int
    end: int
    text: str


@dataclass
class Contract:
    id: str
    text: str
    # clause type -> spans a lawyer marked (empty list = lawyer found no such clause)
    gold: dict[str, list[Span]] = field(default_factory=dict)
    # clause type -> CUAD's description of what counts, e.g. "Is there a cap on liability..."
    descriptions: dict[str, str] = field(default_factory=dict)

    @property
    def passages(self) -> list[Passage]:
        return split_passages(self.text)


def split_passages(text: str, size: int = PASSAGE_CHARS) -> list[Passage]:
    """Split on paragraph breaks where possible, so a passage ends where a clause ends.

    Each passage keeps its character offsets in the original text. That's what lets us compare
    a quote's position with the spans a lawyer marked.
    """
    breaks = [m.end() for m in re.finditer(r"\n\s*\n", text)]
    passages: list[Passage] = []
    start = 0
    while start < len(text):
        hard_end = min(start + size, len(text))
        # latest paragraph break inside the window, but not so early the passage is tiny
        candidates = [b for b in breaks if start + size // 3 <= b <= hard_end]
        end = candidates[-1] if candidates and hard_end < len(text) else hard_end
        chunk = text[start:end]
        if chunk.strip():
            passages.append(Passage(id=len(passages), start=start, end=end, text=chunk))
        start = end
    return passages


_DESCRIPTION = re.compile(r'related to "(?P<cat>[^"]+)".*?Details:\s*(?P<desc>.*)$', re.S)


def parse_cuad(raw: dict) -> dict[str, Contract]:
    contracts: dict[str, Contract] = {}
    for entry in raw["data"]:
        para = entry["paragraphs"][0]
        contract = Contract(id=entry["title"], text=para["context"])
        for qa in para["qas"]:
            m = _DESCRIPTION.search(qa["question"])
            category = m.group("cat") if m else qa["id"].split("__")[-1]
            contract.descriptions[category] = m.group("desc").strip() if m else ""
            contract.gold[category] = [
                Span(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]
            ]
        contracts[contract.id] = contract
    return contracts


def download(dest: Path = DATA_DIR) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(CUAD_URL, timeout=120) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    for name in ("CUADv1.json", "test.json"):
        archive.extract(name, dest)
    return dest / "CUADv1.json"


def load_test_ids(path: Path = TEST_FILE) -> set[str]:
    return {e["title"] for e in json.loads(path.read_text(encoding="utf-8"))["data"]}


@cache
def load(path: Path = CUAD_FILE) -> dict[str, Contract]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `contract-agent download` first.")
    return parse_cuad(json.loads(path.read_text(encoding="utf-8")))
