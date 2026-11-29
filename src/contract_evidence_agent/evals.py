"""Score the agent against the lawyers' labels in CUAD.

Each case is one (contract, clause type) pair. The case files in evals/ are generated once with
a fixed seed and committed, so every run scores the same questions. The test set comes from
CUAD's own test split and is never used while changing prompts or tools.

What we measure, per case:
- did the system report the clause when a lawyer marked one, and "not found" when they didn't?
- when it reported one, does a verified quote overlap the text the lawyer marked?
- how many quotes failed the exact-match check (the model misquoting or inventing text)?
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic_ai.models import Model

from contract_evidence_agent.agent import review
from contract_evidence_agent.corpus import Contract, Span
from contract_evidence_agent.verify import VerifiedFinding

EVAL_DIR = Path("evals")
RESULTS_DIR = EVAL_DIR / "results"

# Clauses lawyers check in due diligence, with a mix of common and rare ones, so the agent is
# tested on saying "not there" as well as finding things. Counts are contracts out of 510.
CATEGORIES = [
    "Governing Law",                # 437
    "Anti-Assignment",              # 374
    "Cap On Liability",             # 275
    "Audit Rights",                 # 214
    "Termination For Convenience",  # 183
    "Exclusivity",                  # 180
    "Change Of Control",            # 121
    "Non-Compete",                  # 119
]
MIN_CONTRACT_CHARS = 50_000  # about 15 pages and up: too long to answer without searching


@dataclass
class Case:
    contract_id: str
    category: str


@dataclass
class CaseResult:
    contract_id: str
    category: str
    gold_present: bool
    model_said_found: bool
    verdict: str            # found | not_found | unsupported | error
    evidence_match: bool    # a verified quote overlaps a lawyer-marked span
    quotes: int
    quotes_failed: int
    failed_reasons: list[str]
    answer: str
    searches: list[str]
    requests: int
    input_tokens: int
    output_tokens: int
    seconds: float
    error: str = ""

    @property
    def correct(self) -> bool:
        """Right answer with the right evidence. A reported clause only counts if its quote is
        where the lawyer marked; a correct "not found" needs no quote."""
        if self.gold_present:
            return self.verdict == "found" and self.evidence_match
        return self.verdict in ("not_found", "unsupported")


def make_cases(contracts: dict[str, Contract], test_ids: set[str], seed: int = 7,
               n_dev: int = 6, n_test: int = 8) -> dict[str, list[Case]]:
    long_ids = sorted(c.id for c in contracts.values() if len(c.text) >= MIN_CONTRACT_CHARS)
    rng = random.Random(seed)
    dev_pool = [i for i in long_ids if i not in test_ids]
    test_pool = [i for i in long_ids if i in test_ids]
    picks = {"dev": rng.sample(dev_pool, n_dev), "test": rng.sample(test_pool, n_test)}
    return {split: [Case(cid, cat) for cid in ids for cat in CATEGORIES]
            for split, ids in picks.items()}


def save_cases(path: Path, cases: list[Case]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(c)) + "\n" for c in cases), encoding="utf-8")


def load_cases(path: Path) -> list[Case]:
    return [Case(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def score_case(contract: Contract, case: Case, verified: VerifiedFinding) -> dict:
    gold = contract.gold.get(case.category, [])
    match = any(s.overlaps(g) for s in verified.spans for g in gold)
    failed = [q for q in verified.quotes if not q.ok]
    return dict(
        gold_present=bool(gold),
        model_said_found=verified.finding.found,
        verdict=verified.verdict,
        evidence_match=match,
        quotes=len(verified.quotes),
        quotes_failed=len(failed),
        failed_reasons=[q.reason for q in failed],
        answer=verified.finding.answer,
    )


async def run_case(contract: Contract, case: Case, model: Model) -> CaseResult:
    t0 = time.perf_counter()
    try:
        r = await review(contract, case.category, model)
    except Exception as e:  # one failed case shouldn't lose the whole run; it's scored wrong
        return CaseResult(case.contract_id, case.category, bool(contract.gold.get(case.category)),
                          False, "error", False, 0, 0, [], "", [], 0, 0, 0,
                          round(time.perf_counter() - t0, 1), error=f"{type(e).__name__}: {e}")
    return CaseResult(
        contract_id=case.contract_id, category=case.category,
        **score_case(contract, case, r.verified),
        searches=r.searches, requests=r.usage.requests,
        input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens,
        seconds=round(time.perf_counter() - t0, 1),
    )


async def run_all(contracts: dict[str, Contract], cases: list[Case], model: Model,
                  concurrency: int = 4) -> list[CaseResult]:
    sem = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> CaseResult:
        async with sem:
            res = await run_case(contracts[case.contract_id], case, model)
            print(f"  {'ok ' if res.correct else 'XX '} {res.verdict:<11} {case.category:<28} "
                  f"{case.contract_id[:50]}", flush=True)
            return res

    return list(await asyncio.gather(*(one(c) for c in cases)))


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def summarise(results: list[CaseResult]) -> dict:
    n = len(results)
    pos = [r for r in results if r.gold_present]
    neg = [r for r in results if not r.gold_present]
    reported = [r for r in results if r.verdict == "found"]
    claimed = [r for r in results if r.model_said_found]
    quotes = sum(r.quotes for r in results)
    return {
        "cases": n,
        "clause_present": len(pos),
        "clause_absent": len(neg),
        "right_answer_right_evidence": _ratio(sum(r.correct for r in results), n),
        "recall": _ratio(sum(r.verdict == "found" and r.evidence_match for r in pos), len(pos)),
        "precision": _ratio(sum(r.gold_present and r.evidence_match for r in reported),
                            len(reported)),
        "correct_not_found": _ratio(sum(r.verdict != "found" for r in neg), len(neg)),
        "model_claims_without_valid_quote": _ratio(
            sum(r.verdict == "unsupported" for r in claimed), len(claimed)),
        "quotes_failed_check": _ratio(sum(r.quotes_failed for r in results), quotes),
        "found_but_wrong_place": sum(r.gold_present and r.verdict == "found"
                                     and not r.evidence_match for r in results),
        "errors": sum(r.verdict == "error" for r in results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "mean_seconds": round(sum(r.seconds for r in results) / n, 1) if n else None,
    }


def by_category(results: list[CaseResult]) -> dict[str, dict]:
    out = {}
    for cat in dict.fromkeys(r.category for r in results):
        rs = [r for r in results if r.category == cat]
        out[cat] = {"cases": len(rs), "correct": sum(r.correct for r in rs)}
    return out


def write_report(split: str, model_name: str, results: list[CaseResult]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = RESULTS_DIR / f"{split}-{stamp}.json"
    path.write_text(json.dumps({
        "split": split, "model": model_name, "run_at": stamp,
        "summary": summarise(results), "by_category": by_category(results),
        "cases": [asdict(r) | {"correct": r.correct} for r in results],
    }, indent=1), encoding="utf-8")
    return path


__all__ = ["Case", "CaseResult", "Span", "make_cases", "run_all", "summarise", "write_report"]
