"""contract-agent: download | make-cases | ask | eval"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from contract_evidence_agent import corpus, evals


def _load_env() -> None:
    env = Path(".env")
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    _load_env()
    ap = argparse.ArgumentParser(prog="contract-agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download CUAD into data/")
    sub.add_parser("make-cases", help="write evals/dev.jsonl and evals/test.jsonl (fixed seed)")
    ask = sub.add_parser("ask", help="review one contract for one clause type")
    ask.add_argument("contract", help="contract id, or a unique part of it")
    ask.add_argument("category", help='clause type, e.g. "Change Of Control"')
    ev = sub.add_parser("eval", help="score the agent on a case file")
    ev.add_argument("--split", default="dev", choices=["dev", "test"])
    ev.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ev.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    if args.cmd == "download":
        print(corpus.download())
        return

    contracts = corpus.load()

    if args.cmd == "make-cases":
        for split, cases in evals.make_cases(contracts, corpus.load_test_ids()).items():
            path = evals.EVAL_DIR / f"{split}.jsonl"
            evals.save_cases(path, cases)
            n_contracts = len({c.contract_id for c in cases})
            print(f"{path}: {len(cases)} cases from {n_contracts} contracts")
        return

    from contract_evidence_agent.agent import openrouter_model, review

    model = openrouter_model()
    if args.cmd == "ask":
        matches = [c for c in contracts if args.contract.lower() in c.lower()]
        if len(matches) != 1:
            raise SystemExit(f"{len(matches)} contracts match {args.contract!r}: {matches[:5]}")
        contract = contracts[matches[0]]
        r = asyncio.run(review(contract, args.category, model))
        v = r.verified
        print(f"Verdict: {v.verdict}\n\n{v.finding.answer}\n")
        for q in v.quotes:
            print(f"  [{'verified' if q.ok else 'REJECTED: ' + q.reason}] {q.text}")
        print(f"\nSearches: {json.dumps(r.searches)}\nModel calls: {r.usage.requests}")
        return

    cases = evals.load_cases(evals.EVAL_DIR / f"{args.split}.jsonl")
    if args.limit:
        cases = cases[: args.limit]
    print(f"Running {len(cases)} {args.split} cases with {model.model_name}")
    results = asyncio.run(evals.run_all(contracts, cases, model, args.concurrency))
    path = evals.write_report(args.split, model.model_name, results)
    print(json.dumps(evals.summarise(results), indent=1))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
