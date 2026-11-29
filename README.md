# Contract Evidence Agent

An agent that reviews long commercial contracts for specific clauses and has to prove every
answer with an exact quote. Code checks each quote against the contract. A claim without a
valid quote is reported as unsupported, never passed on as fact.

It is scored against [CUAD](https://www.atticusprojectai.org/cuad), 510 real contracts filed
with the US SEC in which lawyers marked the text that answers 41 clause questions. So the
question isn't only "did it say yes or no", but "did it quote the same part of the contract a
lawyer marked".

I built it with Claude Code as a coding agent. It is a personal project, with no users.

## How it works

```
"Does this contract restrict assignment?"
        │
        ▼
  Pydantic AI agent ──search_contract──> BM25 over the contract's passages (top 5)
        │          ──read_passages────> full passages plus the one after each
        ▼
  ClauseFinding { found, answer, quotes[] }      (typed output, validated by Pydantic)
        │
        ▼
  Quote check (plain code): is each quote in the contract, word for word, 6+ words?
        │
        ▼
  found  |  not_found  |  unsupported (claimed, but no quote survived the check)
```

- **Passages**: each contract is split into passages of about 1,200 characters, at paragraph
  breaks where possible, keeping their character offsets in the original text.
- **Search**: BM25 in memory, one index per contract. No vector search yet (see decisions).
- **Agent**: [Pydantic AI](https://ai.pydantic.dev) with two tools and a typed output. The model
  chooses what to search for and what to read. At most 12 model calls per question.
- **Quote check**: case, spacing, line breaks, curly quotes and dashes are ignored; anything
  else must match exactly. Matches map back to character offsets in the contract.
- **Model**: any tool-calling model on OpenRouter, set with `MODEL`.

## Run it

```bash
uv sync
uv run contract-agent download              # CUAD into data/ (not committed)
cp .env.example .env                        # add OPENROUTER_API_KEY
uv run contract-agent ask "DovaPharmaceuticals" "Change Of Control"
uv run contract-agent eval --split dev
uv run pytest -q                            # scripted model, no key needed
```

## Evaluation

Each case is one contract and one clause type. Eight clause types that come up in due
diligence, from common (Governing Law, in 437 of 510 contracts) to rare (Change Of Control, 121;
Non-Compete, 119), so the agent is tested on saying a clause is absent as well as finding it.
Contracts are 50,000 characters or longer (roughly 17 to 83 pages here), too long to answer
without searching.

| Set | Contracts | Cases | Clause present | Clause absent |
|---|---|---|---|---|
| `evals/dev.jsonl` (used while improving the agent) | 6 | 48 | 32 | 16 |
| `evals/test.jsonl` (CUAD's test split, scored only) | 8 | 64 | 40 | 24 |

Both files were generated with a fixed seed and committed before the first model run.

**Scoring.** A case is correct when:
- a lawyer marked the clause, the agent reported it, and at least one verified quote overlaps
  the marked text; or
- no lawyer marked it, and the agent did not report it.

A "found" with a real quote from the wrong part of the contract counts as wrong. Also reported:
recall, precision, how often the model claimed a clause with no valid quote, and the share of
quotes that failed the check. Each run saves every case's searches, answer, quotes and token
use to `evals/results/`.

**Baseline without the agent.** Searching each contract for the clause type's name and taking
the top five passages finds the lawyer-marked text in 22 of 32 dev cases and 25 of 40 test
cases. The agent has to beat that to be worth its cost.

### Results

Not run yet.

## Design decisions

- **The quote check is code, not a second model.** A model asked "is this quote real?" can make
  its own mistakes. A string search can't. It catches invented and edited quotes; it can't tell
  whether a real quote supports the answer, which is what the lawyer-span overlap in the eval
  measures.
- **Quotes need at least six words.** "the Company shall" appears in almost every contract and
  proves nothing.
- **Absent is a valid answer.** The prompt says so, and a third of the cases have no such
  clause. An agent that always finds something would score badly here.
- **BM25 only, for now.** Contracts use fixed legal wording, and the agent can search again with
  other words. In my Locum Assistant project, BM25 alone matched hybrid search on the dev set.
  I'll add vector search if the eval shows clauses missed because of unusual wording.
- **A held-out test set.** Prompt and tool changes are judged on dev only. Tuning on the test set
  would make the score look better than the agent is.
- **Limits.** CUAD's marks are one lawyer team's reading, and a clause may appear in more places
  than they marked, so "found but wrong place" includes some answers a lawyer would accept. Those
  cases are listed separately in each results file so they can be checked by hand.
