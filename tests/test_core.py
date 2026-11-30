import asyncio

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from contract_evidence_agent.agent import review
from contract_evidence_agent.corpus import Contract, Span, parse_cuad, split_passages
from contract_evidence_agent.evals import Case, CaseResult, score_case, summarise
from contract_evidence_agent.schema import ClauseFinding
from contract_evidence_agent.search import BM25Index
from contract_evidence_agent.verify import QuoteChecker

FILLER = "The parties shall cooperate in good faith on marketing plans.\n\n" * 40
CLAUSE = ("Neither party may assign this Agreement without the prior written consent of the "
          "other party, except to an Affiliate.")
TEXT = FILLER + "12. Assignment.\n" + CLAUSE + "\n\n" + FILLER


def contract() -> Contract:
    start = TEXT.index(CLAUSE)
    return Contract("C1", TEXT, gold={"Anti-Assignment": [Span(start, start + len(CLAUSE))],
                                      "Non-Compete": []},
                    descriptions={"Anti-Assignment": "Is consent required to assign?"})


def test_passages_cover_text_and_keep_offsets():
    ps = split_passages(TEXT, size=500)
    assert "".join(p.text for p in ps) == TEXT
    assert all(TEXT[p.start:p.end] == p.text for p in ps)


def test_bm25_ranks_the_clause_first():
    idx = BM25Index(split_passages(TEXT, size=500))
    best, _ = idx.search("assign consent", k=1)[0]
    assert CLAUSE in best.text


def test_quote_check_ignores_whitespace_and_curly_quotes():
    text = "Licensee “shall not” assign\n  this Agreement to any party."
    q = QuoteChecker(text).check('Licensee "shall not" assign this Agreement to any party.')
    assert q.ok and q.span == Span(0, len(text))


def test_quote_check_rejects_invented_and_short_quotes():
    checker = QuoteChecker(TEXT)
    assert checker.check("Neither party may assign this Agreement under any circumstances").reason \
        == "not in the contract"
    assert not checker.check("Neither party may assign").ok


def test_claim_without_valid_quote_is_unsupported():
    v = QuoteChecker(TEXT).verify(ClauseFinding(found=True, answer="x",
                                                quotes=["made up words that are not there"]))
    assert v.verdict == "unsupported"


def scripted(final: dict):
    """A fake model: search once, read the top hit, then answer with `final`."""
    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p for m in messages for p in getattr(m, "parts", [])
                   if isinstance(p, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("search_contract", {"query": "assign"})])
        if len(returns) == 1:
            return ModelResponse(parts=[ToolCallPart("read_passages", {"passage_ids": [0]})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, final)])
    return FunctionModel(fn)


def test_agent_finds_clause_with_verified_quote():
    c = contract()
    r = asyncio.run(review(c, "Anti-Assignment", scripted(
        {"found": True, "answer": "Consent needed.", "quotes": [CLAUSE]})))
    assert r.verified.verdict == "found"
    assert r.searches == ["assign"]
    scored = score_case(c, Case("C1", "Anti-Assignment"), r.verified)
    assert scored["evidence_match"] and scored["quotes_failed"] == 0


def test_agent_invented_quote_is_caught_and_scored_wrong():
    c = contract()
    r = asyncio.run(review(c, "Anti-Assignment", scripted(
        {"found": True, "answer": "Consent needed.",
         "quotes": ["Neither party may ever assign or transfer this Agreement at all"]})))
    assert r.verified.verdict == "unsupported"
    scored = score_case(c, Case("C1", "Anti-Assignment"), r.verified)
    assert not scored["evidence_match"] and scored["quotes_failed"] == 1


def _result(gold: bool, verdict: str, match: bool) -> CaseResult:
    return CaseResult("C", "X", gold, verdict != "not_found", verdict, match, 1, 0, [], "", [],
                      1, 0, 0, 0.0)


def test_scoring_requires_right_place_and_rewards_correct_absence():
    results = [_result(True, "found", True), _result(True, "found", False),
               _result(False, "not_found", False), _result(False, "found", True)]
    assert [r.correct for r in results] == [True, False, True, False]
    s = summarise(results)
    assert s["right_answer_right_evidence"] == 0.5
    assert s["recall"] == 0.5 and s["found_but_wrong_place"] == 1


def test_parse_cuad_reads_spans_and_descriptions():
    question = ('Highlight the parts (if any) of this contract related to "Governing Law" '
                "that should be reviewed by a lawyer. Details: Which state's law governs?")
    qa = {"id": "T__Governing Law", "question": question,
          "answers": [{"text": "Delaware law", "answer_start": 16}]}
    raw = {"data": [{"title": "T", "paragraphs": [
        {"context": "abc Governed by Delaware law.", "qas": [qa]}]}]}
    c = parse_cuad(raw)["T"]
    assert c.gold["Governing Law"] == [Span(16, 28)]
    assert c.descriptions["Governing Law"] == "Which state's law governs?"


def test_quote_may_skip_a_page_number_inside_a_sentence():
    # from a CUAD reseller agreement: the PDF's page number "6" sits mid-sentence
    text = ("Reseller shall not import, promote,\n\n\n          distribute, license, market or "
            "sell any products in\n\n" + " " * 39 + "6\n\n          the Territory "
            "which directly compete with the TouchStar Software.")
    quote = ("Reseller shall not import, promote, distribute, license, market or sell any products "
             "in the Territory which directly compete")
    q = QuoteChecker(text).check(quote)
    assert q.ok and q.span is not None and text[q.span.start:q.span.end].endswith("compete")
    # a number that is part of the wording is not removed
    assert not QuoteChecker("within 30\ndays of notice to the other party in writing").check(
        "within days of notice to the other party in writing").ok
