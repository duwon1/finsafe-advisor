"""상담 흐름에 스스로 검사를 붙인다. 판단 모델을 넘길 때만 켜진다."""
from agents.flow import NO_GROUNDED_MESSAGE, consult
from agents.llm import FakeLLM
from core.models import Conditions

QUESTION = "퇴직금 중 3천만 원을 3년 정도 안전하게 굴리고 싶어요."
CONDITIONS = {"purpose": "퇴직금 운용", "period_months": 36, "amount_won": 30000000}
QUOTE = "안정적인 이자 수익을 추구한다"
LOSS = "투자원금의 손실이 발생할 수 있다"
GOOD = {"text": "안정적인 이자를 노려요.", "quote": QUOTE}
LIE = {"text": "원금 잃을 걱정 없이 맡기셔도 돼요.", "quote": QUOTE}


def picked(*recs):
    return {"recommendations": [{"product_id": pid, "reasons": list(reasons)} for pid, *reasons in recs]}


def judged(verdict="맞음", quote=QUOTE, difference="없음", needs=None):
    return {"checks": [{"sentence": "s", "quote": quote, "difference": difference, "verdict": verdict}],
            **({"needs": needs} if needs is not None else {})}


def test_without_a_judge_nothing_changes(customer_by_id, products):
    answers = [CONDITIONS, picked(("F-001", GOOD))]
    old = consult(customer_by_id["C-A"], QUESTION, products, FakeLLM(answers))
    new = consult(customer_by_id["C-A"], QUESTION, products, FakeLLM(answers), judge_llm=None)
    drop = {"log"}
    assert old.model_dump(exclude=drop) == new.model_dump(exclude=drop)
    assert [e["step"] for e in new.log["entries"]] == ["위험 성향 확인", "조건 추출", "적합성 검사", "추천 선택", "사실 검증"]
    assert (new.needs, new.self_checks, new.need_checks) == ([], [], [])


def test_judge_replaces_a_lie_and_answers_needs(customer_by_id, products):
    llm = FakeLLM([CONDITIONS, picked(("F-001", LIE))])
    judge = FakeLLM([{"needs": ["원금 보장"]},
                     judged("틀림", LOSS, "손실이 날 수 있음", needs=[{"quote": LOSS, "answer": "안 맞음"}])])
    judge.model = "judge"
    result = consult(customer_by_id["C-A"], QUESTION, products, llm, judge_llm=judge)
    assert result.status == "추천" and result.log["approval"] == "대기"
    [reason] = result.recommendations[0].reasons
    assert LOSS in reason.text and reason.text == reason.quote
    assert [(c.product_id, c.shown, c.before, c.after) for c in result.self_checks] == [("F-001", "원문", LIE["text"], reason.text)]
    assert result.needs == ["원금 보장"] and [n.answer for n in result.need_checks] == ["안 맞음"]
    steps = {e["step"]: e for e in result.log["entries"]}
    assert steps["꼭 원하는 것"]["detail"] == {"needs": ["원금 보장"], "model": "judge"}
    assert steps["스스로 검사"]["result"] == "그대로 0건, 원문 1건, 지움 0건"
    assert steps["스스로 검사"]["detail"]["product_id"] == "F-001"
    assert steps["스스로 검사"]["detail"]["checks"][0]["before"] == LIE["text"]
    assert steps["사실 검증"]["result"] == "통과 1건, 지운 문장 0건, 뺀 추천 0건"
    assert "3천만 원" in judge.calls[1]["user"]   # 고객이 한 말을 알아야 고객 사정을 틀렸다고 하지 않는다


def test_products_without_any_reason_left_are_dropped(customer_by_id, products):
    fake = {"text": "좋은 상품이에요.", "quote": "설명에 없는 지어낸 구절이다"}
    llm = FakeLLM([CONDITIONS, picked(("F-001", fake), ("F-999", GOOD))])
    judge = FakeLLM([{"needs": []}, judged("정보에 없음", "이것도 지어낸 구절이다", "정보에 없음")])
    result = consult(customer_by_id["C-A"], QUESTION, products, llm, judge_llm=judge)
    assert (result.status, result.message) == ("추천 없음", NO_GROUNDED_MESSAGE)
    assert [(d.product_id, d.reason) for d in result.dropped] == [
        ("F-001", "남은 근거 문장 없음"), ("F-999", "후보에 없는 상품")]
    assert [(r.product_id, r.text) for r in result.removed_sentences] == [("F-001", "좋은 상품이에요.")]
    assert len(judge.calls) == 2   # 후보에 없는 상품은 묻지 않는다


def test_given_conditions_are_not_read_again_and_never_asked_back(customer_by_id, products):
    """대화가 이미 읽고 물었다. 비어 있어도 되묻지 않고 추천한다."""
    llm = FakeLLM([picked(("F-001", GOOD))])
    result = consult(customer_by_id["C-A"], "그냥 추천해 주세요", products, llm, conditions=Conditions())
    assert result.status == "추천" and len(llm.calls) == 1
    assert [e["step"] for e in result.log["entries"]][:2] == ["위험 성향 확인", "조건 추출"]


def test_steps_are_told_as_they_happen(customer_by_id, products):
    seen = []
    llm = FakeLLM([CONDITIONS, picked(("F-001", GOOD))])
    result = consult(customer_by_id["C-A"], QUESTION, products, llm, on_step=lambda entry: seen.append(entry.step))
    assert seen == [e["step"] for e in result.log["entries"]]
