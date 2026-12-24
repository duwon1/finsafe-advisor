"""상품 번호만 답하게 가르치고 채점하는 것."""
import json

import pytest

from agents.llm import FakeLLM
from core.models import Product
from eval.exam import build_item
from eval.labels import Label
from eval.score import ScoreError
from finetune.gemma_data import to_gemma
from finetune.pick import (
    PICK_SYSTEM_PROMPT, PickItem, example, format_picks, from_exam, open_items, pick_prompt, score_items, summary)
from finetune.train import id_token_mask


def product(i, grade=2, kind="주식형", text="설명"):
    return Product(product_id=f"S-{i:03d}", category="증권", product_type=kind, product_name=f"가상 펀드 {i}호 투자", company="",
                   risk_grade=grade, risk_label=f"{grade}등급", principal_protected=False, description=f"{text} {i}")


PRODUCTS = [product(i) for i in range(30)] + [product(i, grade=5, kind="채권형") for i in range(30, 60)]
BY_ID = {p.product_id: p for p in PRODUCTS}


def item(gold=("S-001", "S-003"), risk="적극투자형", shown=tuple(f"S-{i:03d}" for i in range(10))):
    return PickItem(item_id="a", question="오래 넣어 둘 펀드를 찾아요", risk_type=risk, gold_ids=list(gold), shown_ids=list(shown))


# ---- 보여 주는 글

def test_products_are_numbered_from_one_in_the_order_shown():
    text = pick_prompt(item(), BY_ID, 100)
    lines = text.splitlines()
    assert lines[0] == "고객 투자성향: 적극투자형" and lines[1] == "고객 질문: 오래 넣어 둘 펀드를 찾아요"
    assert [l for l in lines if l.endswith("번 상품")] == [f"{n}번 상품" for n in range(1, 11)]
    assert "  이름: 가상 펀드 0호 투자" in lines[lines.index("1번 상품"):lines.index("2번 상품")]


def test_the_product_ids_and_the_answer_never_show():
    text = pick_prompt(item(), BY_ID, 100)
    assert "S-0" not in text and "정답" not in text


def test_a_question_without_a_risk_type_says_so():
    assert "고객 투자성향: 진단 결과 없음" in pick_prompt(item(risk=None), BY_ID, 100)


def test_the_description_is_cut_at_the_limit():
    long = {**BY_ID, "S-000": product(0, text="가" * 500)}
    assert "가" * 300 in pick_prompt(item(), long, 300) and "가" * 301 not in pick_prompt(item(), long, 300)


# ---- 답

def test_answer_is_the_numbers_of_the_right_products_in_the_order_shown():
    assert example(item(gold=("S-003", "S-001")), BY_ID, 100).answer == '{"picks": [2, 4]}'


def test_the_training_text_is_what_ollama_sends_to_gemma():
    text = example(item(), BY_ID, 100).prompt
    assert text.startswith(f"<bos><|turn>system\n{PICK_SYSTEM_PROMPT}<turn|>\n<|turn>user\n고객 투자성향")
    assert text.endswith("<|turn>model\n<|channel>thought\n<channel|>")


def test_a_right_product_that_is_not_shown_is_refused():
    with pytest.raises(ScoreError):
        example(item(gold=("S-020",)), BY_ID, 100)


class Letters:
    """글자 하나가 토큰 하나인 가짜 토크나이저."""
    def __call__(self, text, **_):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_training_knows_which_letters_are_the_picks():
    answer = format_picks([3, 10])
    marked = "".join(c for c, on in zip(answer, id_token_mask(Letters(), answer)) if on)
    assert answer == '{"picks": [3, 10]}' and marked == "310"


def test_the_old_answers_are_marked_as_before():
    answer = '{"product_id": "S-1a", "reasons": [{"text": "3년 [2, 4]"}]}'
    assert "".join(c for c, on in zip(answer, id_token_mask(Letters(), answer)) if on) == "S-1a"


# ---- 문제

def test_an_exam_question_shows_only_what_the_customer_may_buy():
    exam = build_item("질문", "안정추구형", [PRODUCTS[30], PRODUCTS[31]], PRODUCTS, 0)
    made = from_exam(exam)
    assert len(made.shown_ids) == 10 and not set(made.shown_ids) & set(exam.unsuitable_ids)
    assert made.shown_ids == [p for p in exam.candidate_ids if p in made.shown_ids] and made.risk_type == "안정추구형"


def label(question, *golds):
    return Label(question=question, risk_type=None, gold_names=[BY_ID[g].product_name if g in BY_ID else g for g in golds])


def test_an_open_question_gets_ten_products_like_the_right_ones():
    (made,), dropped = open_items([label("처음 보는 질문", "S-030", "S-031")], PRODUCTS, set())
    assert made.risk_type is None and len(set(made.shown_ids)) == 10 and {"S-030", "S-031"} <= set(made.shown_ids)
    assert {BY_ID[p].product_type for p in made.shown_ids} == {"채권형"} and dropped == {"unlinked": 0}


def test_open_questions_are_the_same_every_time():
    labels = [label("질문 하나", "S-001"), label("질문 둘", "S-002", "S-040")]
    assert open_items(labels, PRODUCTS, set()) == open_items(labels, PRODUCTS, set())


def test_an_answer_we_do_not_sell_is_dropped_and_counted():
    made, dropped = open_items([label("질문 하나", "없는 펀드"), label("질문 둘", "S-002")], PRODUCTS, set())
    assert len(made) == 1 and dropped == {"unlinked": 1}


def test_a_question_from_an_exam_stops_everything():
    from finetune.build import question_hash
    with pytest.raises(ScoreError):
        open_items([label("시험 질문", "S-001")], PRODUCTS, {question_hash("시험  질문")})


# ---- 채점

def test_score_counts_the_right_products(tmp_path):
    rows = score_items([item()], BY_ID, FakeLLM([{"picks": [2, 5]}]), 100, tmp_path / "r.jsonl", "m")
    assert rows[0].picked_ids == ["S-001", "S-004"] and rows[0].f1 == 0.5 and not rows[0].format_error


def test_a_number_that_was_not_shown_is_a_format_error(tmp_path):
    rows = score_items([item()], BY_ID, FakeLLM([{"picks": [2, 11]}]), 100, tmp_path / "r.jsonl", "m")
    assert rows[0].format_error and rows[0].f1 == 0


def test_repeated_numbers_count_once_and_only_four_are_kept(tmp_path):
    rows = score_items([item()], BY_ID, FakeLLM([{"picks": [2, 2, 4, 5, 6, 7]}]), 100, tmp_path / "r.jsonl", "m")
    assert rows[0].picked_ids == ["S-001", "S-003", "S-004", "S-005"]


def test_scoring_goes_on_from_where_it_stopped(tmp_path):
    two = [item(), item().model_copy(update={"item_id": "b"})]
    path = tmp_path / "r.jsonl"
    score_items(two[:1], BY_ID, FakeLLM([{"picks": [2, 4]}]), 100, path, "m")
    rows = score_items(two, BY_ID, FakeLLM([{"picks": [2, 4]}]), 100, path, "m")
    assert [r.item_id for r in rows] == ["a", "b"] and len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_rows_of_another_model_or_length_are_not_mixed(tmp_path):
    path = tmp_path / "r.jsonl"
    score_items([item()], BY_ID, FakeLLM([{"picks": [2, 4]}]), 100, path, "m")
    for limit, model in ((100, "다른 모델"), (200, "m")):
        with pytest.raises(ScoreError):
            score_items([item()], BY_ID, FakeLLM([]), limit, path, model)


def test_the_summary_has_only_numbers(tmp_path):
    rows = score_items([item()], BY_ID, FakeLLM([{"picks": [2, 4, 5]}]), 100, tmp_path / "r.jsonl", "m")
    made = summary(rows)
    assert made["f1"] == 0.8 and made["n"] == 1 and made["picked"] == 3 and made["by_risk_type"]["적극투자형"]["f1"] == 0.8
    assert "펀드" not in json.dumps(made, ensure_ascii=False)
