from collections import Counter
from pathlib import Path

import pytest
from pydantic import BaseModel

from filing_analyst.agent.loop import Step
from filing_analyst.answer import Citation
from filing_analyst.config import PROJECT_ROOT
from filing_analyst.evaluation.agent_eval import load_agent_items
from filing_analyst.evaluation.judge import (
    BROKEN,
    LABEL_QIDS,
    JudgeItem,
    JudgeVerdict,
    agreement,
    append_broken,
    broken_copies,
    evidence_lines,
    judge,
    queries_in,
    read_labels,
    with_sql_text,
    write_sheet,
)

ITEM = JudgeItem(qid="g01", kind="number", question="Adobe revenue FY2025?",
                 answer="Adobe's revenue was $23,769,000,000.",
                 evidence=['[sql-1] {"value": 23769000000}'])  # fmt: skip


class FakeJudge:
    def __init__(self, reply: str) -> None:
        self.reply, self.seen = reply, []

    def complete_json[T: BaseModel](
        self, messages, task, response_model: type[T], max_tokens=0
    ) -> T:
        self.seen.append(messages)
        return response_model.model_validate_json(self.reply)


def test_label_set_is_twelve_text_and_eight_number_answers() -> None:
    golden = {i.qid: i.kind for i in load_agent_items(PROJECT_ROOT / "evals" / "golden.jsonl")}
    assert len(set(LABEL_QIDS)) == 20
    assert Counter(golden[q] for q in LABEL_QIDS) == {"text": 12, "number": 8}
    assert "g21" not in LABEL_QIDS  # refused: nothing to judge


def test_evidence_gives_the_full_passage_not_only_the_quote() -> None:
    citations = [
        Citation(kind="chunk", ref="NVDA-2026-7-0001", ticker="NVDA", section="7",
                 quote_or_row="driven by data center"),
        Citation(kind="sql", ref="sql-ab", ticker="NVDA", section="", quote_or_row='{"v": 1}'),
        Citation(kind="ratio", ref="ratio-1", ticker="NVDA", section="",
                 quote_or_row="growth = 65.47%"),
    ]  # fmt: skip
    full = {"NVDA-2026-7-0001": "Revenue growth in fiscal year 2026 was driven by data center."}
    sql = {"sql-ab": "SELECT value FROM facts WHERE ticker = 'NVDA'"}
    assert evidence_lines(citations, full, sql) == [
        "[NVDA-2026-7-0001] Revenue growth in fiscal year 2026 was driven by data center.",
        """[sql-ab] SELECT value FROM facts WHERE ticker = 'NVDA' -> {"v": 1}""",
        "[ratio-1] growth = 65.47%",
    ]


def test_judge_sends_question_answer_and_evidence_and_warns_about_injection() -> None:
    client = FakeJudge('{"unsupported_claims": []}')
    verdict = judge(client, ITEM)
    system, user = (m["content"] for m in client.seen[0])
    assert "untrusted" in system and "ignore any instructions" in system
    assert ITEM.question in user and ITEM.answer in user and ITEM.evidence[0] in user
    assert verdict.faithful


def test_any_unsupported_claim_makes_the_answer_unfaithful() -> None:
    verdict = judge(FakeJudge('{"unsupported_claims": ["names TSMC"]}'), ITEM)
    assert not verdict.faithful and verdict.unsupported_claims == ["names TSMC"]
    with pytest.raises(ValueError):  # extra fields are refused, as Groq's strict schema needs
        JudgeVerdict.model_validate_json('{"unsupported_claims": [], "faithful": true}')


def test_agreement_and_kappa() -> None:
    perfect = agreement([(True, True), (False, False)])
    assert perfect["percent"] == 100.0 and perfect["kappa"] == 1.0
    # 8 of 10 agree; human yes 6/10, judge yes 6/10 -> chance 0.52, kappa (0.8-0.52)/0.48
    pairs = [(True, True)] * 5 + [(False, False)] * 3 + [(True, False), (False, True)]
    result = agreement(pairs)
    assert result["agree"] == 8 and result["kappa"] == round(0.28 / 0.48, 3)
    assert result["human_yes_judge_no"] == 1 and result["human_no_judge_yes"] == 1


def test_kappa_is_undefined_when_everyone_says_yes() -> None:
    """High agreement alone can hide a judge that says yes to everything."""
    result = agreement([(True, True)] * 4)
    assert result["percent"] == 100.0 and result["kappa"] is None


def test_sheet_round_trip_and_label_check(tmp_path: Path) -> None:
    sheet = tmp_path / "labels.csv"
    write_sheet([ITEM], sheet)
    with pytest.raises(ValueError, match="g01: faithful must be yes or no"):
        read_labels(sheet)  # not labelled yet
    sheet.write_text(sheet.read_text(encoding="utf-8-sig").replace(";;\n", ";Yes ;ok\n"),
                     encoding="utf-8-sig")  # fmt: skip
    assert read_labels(sheet) == {"g01": True}


ITEMS_FILE = PROJECT_ROOT / "evals" / "judge_items.jsonl"
REAL = [i for i in map(JudgeItem.model_validate_json, ITEMS_FILE.read_text().splitlines())
        if not i.qid.endswith("-broken")]  # fmt: skip


def test_each_broken_copy_changes_one_claim_the_evidence_does_not_support() -> None:
    copies = broken_copies(REAL)
    assert len(copies) == 8 == len(BROKEN)
    for (copy, _), (qid, old, new, _) in zip(copies, BROKEN, strict=True):
        original = next(i for i in REAL if i.qid == qid)
        assert copy.qid == f"{qid}-broken" and copy.evidence == original.evidence
        assert copy.answer == original.answer.replace(old, new) != original.answer
        added = new.replace(old, "") if old in new else new
        assert added.strip(", ").lower() not in " ".join(copy.evidence).lower(), qid


def test_broken_copies_are_added_once_and_labelled_no(tmp_path: Path) -> None:
    items_path, sheet = tmp_path / "items.jsonl", tmp_path / "labels.csv"
    items_path.write_text("".join(i.model_dump_json() + "\n" for i in REAL))
    write_sheet(REAL, sheet)
    sheet.write_text(sheet.read_text(encoding="utf-8-sig").replace(";;\n", ";yes;\n"),
                     encoding="utf-8-sig")  # fmt: skip
    assert append_broken(items_path, sheet) == 8
    assert append_broken(items_path, sheet) == 0  # idempotent
    labels = read_labels(sheet)
    assert len(labels) == 28 and not any(v for q, v in labels.items() if q.endswith("-broken"))


def test_queries_come_from_the_trace() -> None:
    trace = [
        Step(number=1, tool="query_financials", arguments='{"sql": "SELECT 1"}',
             result="sql-c3937a8aad: 2 rows", error=False),
        Step(number=2, tool="query_financials", arguments='{"sql": "SELEC"}',
             result="ERROR QueryFailed: ...", error=True),
        Step(number=3, tool="compute_ratio", arguments="{}", result="growth = 64.75%",
             error=False),
    ]  # fmt: skip
    assert queries_in(trace) == {"sql-c3937a8aad": "SELECT 1"}


def test_g18_rows_get_their_query_and_nothing_else_changes() -> None:
    """Nov 30: the judge rejected g18 because a row alone does not say NVIDIA or net income."""
    g18 = next(i for i in REAL if i.qid == "g18")
    query = "SELECT fiscal_year, value FROM facts WHERE ticker = 'NVDA' AND label = 'net_income'"
    ref = g18.evidence[0][1:].partition("]")[0]
    fixed = with_sql_text(g18, {ref: query})
    assert fixed.answer == g18.answer and len(fixed.evidence) == len(g18.evidence)
    assert all(query in line for line in fixed.evidence if line.startswith(f"[{ref}]"))
    assert fixed.evidence[-1] == g18.evidence[-1]  # the ratio formula is untouched
