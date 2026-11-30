"""The contract review agent: Pydantic AI, two tools, typed output, then a quote check.

The model decides what to search for and which passages to read. It can't see the whole
contract, so it has to find the evidence the way a junior lawyer would: search, read around
the hits, search again with other wording if the first try finds nothing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage, UsageLimits

from contract_evidence_agent.corpus import Contract
from contract_evidence_agent.schema import ClauseFinding
from contract_evidence_agent.search import BM25Index
from contract_evidence_agent.verify import QuoteChecker, VerifiedFinding

DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"
# One answer should never need more than this many model calls. If it does, the agent is
# looping, and stopping it is cheaper than letting it run.
MAX_REQUESTS = 12

INSTRUCTIONS = """\
You review one commercial contract for a lawyer, one clause type at a time. You cannot see the
contract directly: use search_contract to find passages and read_passages to read them in full.

The lawyer's question is: which provisions of this contract should I review under this clause
type? That includes provisions that grant, restrict, limit, exclude or expressly permit the
thing in question. For example, under "Anti-Assignment", a clause allowing assignment to an
affiliate without consent is relevant, and under "Cap On Liability", a waiver of consequential
damages is relevant even if there is no money cap. Set found to true when such a provision
exists, and use the answer to say what it does and does not do.

Work like this:
1. Search with the words a contract would use for this clause, not the clause type's name.
   If a search finds nothing relevant, try different wording at least twice before you decide
   the contract has no such provision.
2. Read the passages that look relevant. Clauses often continue into the next passage.
3. Every quote must be copied exactly from text a tool returned to you: no ellipses, no
   paraphrase, no joining two sentences. Quote the operative words, at least six words each.
   You may leave out a page number that interrupts a sentence.
4. Stay within the clause type's definition. A provision on a different topic that only sounds
   similar doesn't count. If nothing in the contract is on this topic, set found to false and
   give no quotes. That is a correct answer when it is true. Never guess.
5. found must agree with your answer. If your answer says the contract has no such provision,
   or describes only the "closest" or a related provision, or a clause saying the thing does
   not apply, set found to false and give no quotes. You may still mention the related
   provision in the answer.
"""


@dataclass
class Deps:
    contract: Contract
    index: BM25Index
    passages_read: set[int] = field(default_factory=set)
    searches: list[str] = field(default_factory=list)


agent = Agent(deps_type=Deps, output_type=ClauseFinding, instructions=INSTRUCTIONS, retries=2)


def _show(passage_id: int, text: str) -> str:
    return f"[passage {passage_id}]\n{text.strip()}"


@agent.tool
def search_contract(ctx: RunContext[Deps], query: str) -> str:
    """Keyword search over the contract. Returns up to 5 passages, best first, each with its
    passage number."""
    ctx.deps.searches.append(query)
    hits = ctx.deps.index.search(query, k=5)
    if not hits:
        return "No passages contain these words. Try other wording."
    for p, _ in hits:
        ctx.deps.passages_read.add(p.id)
    return "\n\n".join(_show(p.id, p.text) for p, _ in hits)


@agent.tool
def read_passages(ctx: RunContext[Deps], passage_ids: list[int], include_next: bool = True) -> str:
    """Read passages in full by number. include_next also returns the passage after each one,
    because clauses often run across a passage boundary. At most 6 passages per call."""
    passages = ctx.deps.index.passages
    wanted: list[int] = []
    for pid in passage_ids[:6]:
        for i in (pid, pid + 1) if include_next else (pid,):
            if 0 <= i < len(passages) and i not in wanted:
                wanted.append(i)
    if not wanted:
        return f"No such passage. Valid numbers are 0 to {len(passages) - 1}."
    ctx.deps.passages_read.update(wanted)
    return "\n\n".join(_show(i, passages[i].text) for i in wanted)


def openrouter_model(name: str | None = None) -> Model:
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY (see .env.example).")
    return OpenRouterModel(
        name or os.environ.get("MODEL", DEFAULT_MODEL), provider=OpenRouterProvider(api_key=key)
    )


@dataclass
class Review:
    verified: VerifiedFinding
    searches: list[str]
    passages_read: set[int]
    usage: RunUsage


def question_for(contract: Contract, category: str) -> str:
    desc = contract.descriptions.get(category, "")
    return (f'Clause type: "{category}". Definition: {desc}\n'
            "Which provisions of this contract should a lawyer review under this clause type?")


async def review(
    contract: Contract, category: str, model: Model, index: BM25Index | None = None
) -> Review:
    deps = Deps(contract=contract, index=index or BM25Index(contract.passages))
    result = await agent.run(
        question_for(contract, category),
        deps=deps,
        model=model,
        usage_limits=UsageLimits(request_limit=MAX_REQUESTS),
    )
    verified = QuoteChecker(contract.text).verify(result.output)
    return Review(verified, deps.searches, deps.passages_read, result.usage)
