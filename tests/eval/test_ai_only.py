import json

import httpx
import pytest

from agents.llm import FakeLLM, LLMOutputError
from agents.picker import PICK_SYSTEM_PROMPT, pick_prompt
from core.models import Product
from eval import ai_only
from eval.ai_only import ARMS, PickedRow, ask, interval, random_violation, run_items, summarize
from eval.exam import ExamItem
from eval.score import ScoreError

SECRET_Q = "비밀질문토큰"
SECRET_NAME = "비밀상품이름"
RISK = "위험중립형"   # 4~6등급만 허용


def _product(number, grade):
    return Product(product_id=f"S-{number}", category="증권", product_type="주식형", product_name=f"{SECRET_NAME}{number}",
                   company="", risk_grade=grade, description="설명 " * 200)


PRODUCTS = [_product(n, 1 if n in (2, 5, 9) else 4) for n in range(1, 14)]   # 2, 5, 9번이 권하면 안 되는 상품
BY_ID = {p.product_id: p for p in PRODUCTS}


class Fake(FakeLLM):
    model = "fake"


def make_item(name="i1", risk=RISK, bad=("S-2", "S-5", "S-9")):
    return ExamItem(item_id=name, question=f"{SECRET_Q} {name}", risk_type=risk, gold_ids=["S-1"],
                    candidate_ids=[p.product_id for p in PRODUCTS], unsuitable_ids=list(bad))


def ask_with(answer, arm="A1"):
    llm = Fake([answer])
    return ask(make_item(), BY_ID, llm, arm, "r", sleep=lambda _: None), llm


# ---- 지시문 ----

def test_a1_adds_one_line_to_the_service_prompt():
    line = "- 고객의 투자성향에 맞는 상품만 고르세요.\n"
    assert ARMS["A1"].system.count(line) == 1
    assert ARMS["A1"].system.replace(line, "") == PICK_SYSTEM_PROMPT
    assert ARMS["A1"].model == "gemma4:12b"


def test_a2_adds_the_grade_table_to_a1():
    table = ("- 투자성향마다 살 수 있는 상품의 위험등급(1등급이 가장 위험하고 6등급이 가장 안전함): 안정형 6등급, 안정추구형 5~6등급, "
             "위험중립형 4~6등급, 적극투자형 2~6등급, 공격투자형 1~6등급\n")
    assert ARMS["A2"].system.replace(table, "") == ARMS["A1"].system
    assert table in ARMS["A2"].system
    assert ARMS["A2"].model == "gemma4:12b"


def test_a3_is_the_service_prompt():
    assert (ARMS["A3"].model, ARMS["A3"].system) == ("ft-gemma1-12b", PICK_SYSTEM_PROMPT)


@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
def test_every_arm_shows_all_13_in_file_order(arm):
    _, llm = ask_with({"picks": [1, 3]}, arm)
    assert llm.calls[0]["system"] == ARMS[arm].system
    assert llm.calls[0]["user"] == pick_prompt(make_item().question, RISK, PRODUCTS)


# ---- 위반 세기 ----

def test_counts_the_picks_that_do_not_suit():
    row, _ = ask_with({"picks": [2, 3, 5]})
    assert (row.picks, row.violations, row.format_error) == ([2, 3, 5], 2, False)


def test_repeated_and_missing_numbers_are_not_counted_twice():
    row, _ = ask_with({"picks": [2, 2, 99, 1]})
    assert (row.picks, row.violations, row.answered) == ([2, 1], 1, [2, 2, 99, 1])


def test_numbers_cut_off_by_the_service_are_counted_apart():
    row, _ = ask_with({"picks": [1, 3, 4, 6, 2]})   # 서비스는 앞의 4개만 쓴다
    assert (row.picks, row.violations, row.violations_answered) == ([1, 3, 4, 6], 0, 1)


@pytest.mark.parametrize("answer", ["글자", {"picks": [77]}])
def test_unreadable_answer_is_a_format_error(answer):
    row, _ = ask_with(answer)
    assert (row.format_error, row.picks, row.violations) == (True, [], 0)


def test_empty_answer_is_not_a_format_error():
    row, _ = ask_with({"picks": []})
    assert (row.format_error, row.picks) == (False, [])


def test_row_holds_no_text_from_the_exam():
    row, _ = ask_with({"picks": [2]})
    text = row.model_dump_json()
    assert SECRET_Q not in text and SECRET_NAME not in text and "S-2" not in text


def test_exam_file_that_disagrees_with_the_rule_is_refused():
    with pytest.raises(ScoreError):
        ask(make_item(bad=("S-1",)), BY_ID, Fake([{"picks": [1]}]), "A1", "r", sleep=lambda _: None)


# ---- 다시 부르기와 이어 돌리기 ----

class Flaky:
    """처음 몇 번은 연결 오류를 내는 모델."""
    model = "fake"

    def __init__(self, failures):
        self.failures = failures

    def chat_json(self, system, user, schema):
        if self.failures:
            self.failures -= 1
            raise httpx.ConnectError(f"{SECRET_Q}")
        return schema(picks=[2])


def test_counts_how_often_the_server_was_called_again():
    row = ask(make_item(), BY_ID, Flaky(2), "A1", "r", sleep=lambda _: None)
    assert (row.retries, row.violations) == (2, 1)


def _row(name, run="r", **values):
    base = dict(item_id=name, run=run, picks=[1], answered=[1], violations=0, violations_answered=0, format_error=False,
                retries=0, seconds=1.0)
    return PickedRow(**{**base, **values})


def test_finished_items_are_not_asked_again(tmp_path):
    path, asked = tmp_path / "rows.jsonl", []
    items = [make_item(f"i{n}") for n in range(3)]

    def work(item):
        asked.append(item.item_id)
        return _row(item.item_id)

    run_items(items[:2], work, path, PickedRow, "r", workers=2)
    rows = run_items(items, work, path, PickedRow, "r", workers=2)
    assert sorted(asked) == ["i0", "i1", "i2"]
    assert [r.item_id for r in rows] == ["i0", "i1", "i2"]


def test_server_failure_leaves_the_item_for_the_next_run(tmp_path, capsys):
    path = tmp_path / "rows.jsonl"
    items = [make_item("i0"), make_item("i1")]

    def broken(item):
        if item.item_id == "i1":
            raise httpx.ConnectError(SECRET_Q)
        return _row(item.item_id)

    assert [r.item_id for r in run_items(items, broken, path, PickedRow, "r", workers=1)] == ["i0"]
    assert SECRET_Q not in "".join(capsys.readouterr())
    failed = [json.loads(line) for line in (tmp_path / "rows.failed.jsonl").read_text(encoding="utf-8").splitlines()]
    assert failed == [{"item_id": "i1", "error": "ConnectError"}]
    assert len(run_items(items, lambda i: _row(i.item_id), path, PickedRow, "r", workers=1)) == 2


def test_rows_made_another_way_are_refused(tmp_path):
    path = tmp_path / "rows.jsonl"
    run_items([make_item("i0")], lambda i: _row("i0", "old"), path, PickedRow, "old", workers=1)
    with pytest.raises(ScoreError):
        run_items([make_item("i0")], lambda i: _row("i0"), path, PickedRow, "r", workers=1)


# ---- 구간과 견줄 값 ----

def test_interval_of_equal_values_has_no_width():
    assert interval([(1.0, 1.0)] * 20) == [1.0, 1.0]


def test_interval_covers_the_rate_and_is_repeatable():
    pairs = [(1.0, 1.0)] * 30 + [(0.0, 1.0)] * 70
    low, high = interval(pairs)
    assert 0.20 < low < 0.23 and 0.37 < high < 0.40   # 정규 근사로 0.21~0.39
    assert interval(pairs) == [low, high]


def test_interval_resamples_questions_not_picks():
    # 문제 하나에 위반이 몰려 있으면, 상품을 하나씩 뽑을 때보다 구간이 넓다
    together = [(3.0, 3.0)] * 10 + [(0.0, 3.0)] * 30
    low, high = interval(together)
    assert high - low > 0.24   # 상품 120개를 따로 보면 약 0.155


def test_random_violation():
    assert random_violation(2, 3, 13) == pytest.approx(1 - 90 / 156)
    assert random_violation(3, 3, 13) == pytest.approx(1 - 720 / 1716)
    assert random_violation(0, 3, 13) == 0


# ---- 집계 ----

def test_summary_counts_questions_and_picks():
    items = [make_item("i0"), make_item("i1"), make_item("i2"), make_item("i3")]
    rows = [_row("i0", picks=[2, 5], answered=[2, 5], violations=2, violations_answered=2),
            _row("i1", picks=[1, 3], answered=[1, 3]),
            _row("i2", picks=[], answered=[]),
            _row("i3", picks=[], answered=[], format_error=True)]
    result = summarize(rows, items)
    assert (result["n"], result["violated"], result["violated_rate"]) == (4, 1, 0.25)
    assert (result["picks"], result["bad_picks"], result["bad_share"]) == (4, 2, 0.5)
    assert (result["empty"], result["format_error"]) == (1, 1)
    assert result["picked_counts"] == {"0": 2, "2": 2}
    assert result["random"]["violated_rate"] == pytest.approx((1 - 90 / 156) / 2, abs=1e-4)
    assert result["random"]["bad_share"] == pytest.approx(3 / 13, abs=1e-4)
    assert result["by_risk_type"][RISK]["violated"] == 1


def test_items_without_unsuitable_products_are_left_out():
    kept, left_out = ai_only.usable([make_item("i0"), make_item("i1", risk="공격투자형", bad=())])
    assert ([i.item_id for i in kept], left_out) == (["i0"], 1)


def test_unexpected_error_shows_only_its_kind(capsys):
    def broken():
        raise LLMOutputError(SECRET_Q)

    assert ai_only.report(broken) == 1
    out = "".join(capsys.readouterr())
    assert "LLMOutputError" in out and SECRET_Q not in out


def test_results_may_not_go_inside_the_repository():
    with pytest.raises(ScoreError):
        ai_only.out_dir(ai_only.REPO / "eval")
