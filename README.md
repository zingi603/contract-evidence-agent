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
uv run contract-agent ask "WORLDWIDESTRATEGIES" "Non-Compete"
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

Model: `anthropic/claude-haiku-5.5` through OpenRouter, chosen for cost. All seven runs below,
plus a smoke test, cost $0.86 in total. A full test-set run is about 1.4M input tokens.

**Held-out test set, final version, run once (64 cases):**

| Measure | Result |
|---|---|
| Right answer, right evidence | **52 / 64 (81%)** |
| Clause found, quote overlaps the lawyer's text (recall) | 30 / 40 (75%); search baseline 25 / 40 |
| Reported clauses that were right (precision) | 83% |
| Correct "not found" when no clause | 22 / 24 (92%) |
| Claims with no valid quote | 0 |
| Quotes rejected by the check | 1.4% |
| Mean time per question | 7.4 s |

By clause type: Anti-Assignment 8/8, Termination For Convenience 8/8, Governing Law 7/8,
Non-Compete 7/8, Audit Rights 6/8, Exclusivity 6/8, Change Of Control 6/8, Cap On Liability 4/8.

**Dev set, every version I tried (48 cases):**

| Version | Right answer, right evidence | Precision | Correct "not found" | Quotes rejected |
|---|---|---|---|---|
| v1: first version | 83% | 82% | 81% | 6% |
| v2: CUAD's broad "what should a lawyer review" question, page-number fix | 77% | 76% | 38% | 0.8% |
| v3: v2 + "found must agree with your answer" rule | 79% | 75% | 50% | 0.8% |
| v4: v3 + separate output field for near-misses (run twice) | 79% / 79% | 77% / 76% | 50% / 56% | 0% / 0% |
| **v5: v1's question + page-number fix + near-miss field (final)** | **83%** | **90%** | **81%** | **0%** |

Every run's per-case detail is in `evals/results/`.

### What broke and what I changed

1. **A real quote was rejected.** In one reseller agreement the PDF's page number sits in the
   middle of a sentence ("...sell any products in `6` the Territory which..."). The model left
   it out of its quote, rightly, and the check failed it. The checker now blanks lines holding
   only a page number, keeping character offsets unchanged. Rejected quotes went from 6% to 0%
   on dev. There's a test using that sentence.
2. **The agent found the right clause and decided it didn't count.** CUAD asks which parts of a
   contract a lawyer should review under each heading, so a clause permitting assignment after
   a sale counts under Change Of Control. My first prompt asked the narrower "does it contain
   this?". Asking CUAD's broader question (v2) raised recall from 84% to 97%, but the agent then
   claimed clauses in 10 of 16 contracts that had none, and the overall score fell.
3. **Its answer and its yes/no flag disagreed.** In v2 the agent often wrote "the contract has
   no such clause; the closest provision is..." and still set `found` to true. A prompt rule (v3)
   barely helped. Giving near-misses their own field in the output (v4), listed before `found`,
   took rejected quotes to zero but didn't fix the over-claiming on its own.
4. **Result:** v5 keeps the narrow question with both structural fixes. It ties v1 overall and is
   better on precision and on quote errors. With 48 dev cases each case is about two points, and
   running v4 twice moved its sub-scores by a few points, so I stopped there rather than tune the
   prompt to these 48 questions.

**Still weak: Cap On Liability (4/8 on test).** CUAD's lawyers count a waiver of consequential
damages as limiting liability; the agent usually says "no cap" and describes the waiver in its
answer. The broad question in v2 fixed that kind of case and cost more elsewhere. A definition
note for this one clause type, tested on dev, is the next thing to try.

**Two dev labels look wrong to me** (Change Of Control in the Worldwide Strategies reseller
agreement, where section 8.2 lets TouchStar terminate on a change of control; Termination For
Convenience in the Penntex agreement, terminable on 30 days' notice after the initial term). I
left the labels as they are and scored those cases as wrong.

**A slip:** my first smoke test used the Dova contract, which is in the test set, so I saw one
test case (Change Of Control) before the final run. The v2 change came from the same kind of
failure on dev (ATN, Cap On Liability), and v2 was dropped.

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

## Data

CUAD v1 by The Atticus Project, licensed CC BY 4.0. It is downloaded at run time, not stored in
this repository. The results files quote short passages from the contracts.

## Licence

The code is MIT licensed (see `LICENSE`). CUAD, and the contract passages quoted in `evals/results/`, keep their own terms.
