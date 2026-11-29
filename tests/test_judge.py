from collections import Counter
from pathlib import Path

import pytest
from pydantic import BaseModel

from filing_analyst.answer import Citation
from filing_analyst.config import PROJECT_ROOT
from filing_analyst.evaluation.agent_eval import load_agent_items
from filing_analyst.evaluation.judge import (
    LABEL_QIDS,
    JudgeItem,
    JudgeVerdict,
    agreement,
    evidence_lines,
    judge,
    read_labels,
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
    assert evidence_lines(citations, full) == [
        "[NVDA-2026-7-0001] Revenue growth in fiscal year 2026 was driven by data center.",
        '[sql-ab] {"v": 1}',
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
