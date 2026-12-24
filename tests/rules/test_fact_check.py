from core.models import DroppedRecommendation, Reason, Recommendation, RemovedSentence
from rules.fact_check import FACT_CHECK_BASIS, check_numbers, has_hanja, fact_check


def test_basis_text():
    assert FACT_CHECK_BASIS == "금융소비자보호법 제19조 제3항"


def test_hanja_detected_but_product_name_allowed(product_by_id):
    p = product_by_id["F-002"]
    assert has_hanja("이 상품은 安定적인 수익을 노립니다.", p) is True
    assert has_hanja("단기 국채에 투자합니다.", p) is False
    named = p.model_copy(update={"product_name": "가상 韓國 채권 펀드"})
    assert has_hanja("가상 韓國 채권 펀드는 단기 국채에 투자합니다.", named) is False


def test_hanja_sentence_is_removed(products):
    good = Reason(text="총보수가 연 0.15%로 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")
    mixed = Reason(text="언제든 換매할 수 있습니다.", quote="언제든 환매할 수 있다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[good, mixed])], products, set())
    assert result.kept == [Recommendation(product_id="F-001", reasons=[good])]
    assert result.removed_sentences == [RemovedSentence(
        product_id="F-001", text="언제든 換매할 수 있습니다.", reason="한자 섞임")]


def test_removes_failing_sentence_and_keeps_rest(products):
    good = Reason(text="총보수가 연 0.15%로 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")
    bad = Reason(text="총보수가 연 0.9%입니다.", quote="언제든 환매할 수 있다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[good, bad])], products, set())
    assert result.kept == [Recommendation(product_id="F-001", reasons=[good])]
    assert result.removed_sentences == [RemovedSentence(
        product_id="F-001", text="총보수가 연 0.9%입니다.", reason="숫자가 상품 정보와 다름: 0.9")]


def test_unknown_product_is_dropped(products):
    rec = Recommendation(product_id="F-999", reasons=[Reason(text="좋습니다.", quote="언제든 환매할 수 있다")])
    result = fact_check([rec], products, set())
    assert result.kept == []
    assert result.dropped == [DroppedRecommendation(product_id="F-999", reason="후보에 없는 상품")]


def test_recommendation_without_remaining_sentence_is_dropped(products):
    rec = Recommendation(product_id="F-002", reasons=[
        Reason(text="원금 보장 상품입니다.", quote="원금이 100% 보장되는 상품이다")])
    result = fact_check([rec], products, set())
    assert result.removed_sentences[0].reason == "인용이 상품 정보에 없음"
    assert result.dropped == [DroppedRecommendation(product_id="F-002", reason="남은 근거 문장 없음")]


def test_candidate_product_ids_are_not_numbers(products, product_by_id):
    # 「F-002」의 2는 상품 정보의 숫자가 아니라 흐름이 프롬프트에 넣은 후보 ID다
    compare = Reason(text="F-002보다 보수가 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[compare])], products, set())
    assert result.kept == [Recommendation(product_id="F-001", reasons=[compare])]
    f001 = product_by_id["F-001"]
    assert check_numbers("2가지 장점이 있습니다.", f001, set(), product_ids=["F-001", "F-002"]) == (
        "숫자가 상품 정보와 다름: 2")


def test_kept_quote_is_original_source_span(products):
    reason = Reason(text="언제든 환매할 수 있습니다.", quote="언제든 환매할수 있다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[reason])], products, set())
    assert result.kept[0].reasons[0].quote == "언제든 환매할 수 있다"
