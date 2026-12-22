import pytest

from core.models import DroppedRecommendation, Reason, Recommendation, RemovedSentence
from rules.fact_check import FACT_CHECK_BASIS, check_numbers, find_banned, has_hanja, fact_check


def test_basis_text():
    assert FACT_CHECK_BASIS == "금융소비자보호법 제19조 제3항"


@pytest.mark.parametrize("text", [
    "원금 보장 상품이라 안심하셔도 됩니다.", "원금이 보장되어 안전합니다.", "수익이 보장됩니다.",
    "확정 수익을 받을 수 있습니다.", "수익률이 확정되어 있습니다.", "손실이 없습니다.",
    "무조건 오르는 상품입니다.", "반드시 수익이 납니다.", "절대 안전한 상품입니다.",
    "원금도 보장됩니다.", "수익도 보장됩니다.", "손실도 없습니다.", "원금만 보장됩니다."])
def test_banned_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    "원금이 보장되지 않는 상품입니다.", "원금 보장이 되지 않으므로 손실이 날 수 있습니다.",
    "수익이 보장되지 않습니다.", "예금자보호법에 따라 보호되지 않습니다.",
    "원금 보장이 안 됩니다.", "원금 보장 안됩니다.", "원금이 보장이 안 돼요."])
def test_negated_disclosure_is_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None


@pytest.mark.parametrize("text", [
    "손실이 없다고 보장할 수 없습니다.", "원금 보장 상품이 아닙니다.", "예금처럼 원금이 보장되는 상품은 아닙니다.",
    "원금을 보장하지 못합니다.", "원금이 보장된다고 할 수 없습니다.", "수익이 확정되지 않습니다.",
    "수익률이 확정되어 있지 않습니다.", "무조건 수익이 나는 것은 아닙니다.", "절대 안전한 상품은 아닙니다.",
    "반드시 수익이 나는 것은 아닙니다.",
    "원금을 보장하고 있지 않습니다.", "원금 보장 상품이 아니라 실적배당 상품입니다.", "원금 보장 장치가 없습니다.",
    # 금지 표현의 두 낱말이 떨어져 있을 뿐인 보통 문장
    "수익보다 보장이 목적인 상품입니다.", "수익률은 낮지만 보장 범위가 넓습니다.",
    "수익률은 기준가가 확정된 뒤 정해집니다.", "손실 보전이 없습니다."])
def test_other_negated_disclosures_are_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None


@pytest.mark.parametrize("text", [
    "원금 손실이 전혀 없습니다.", "확정된 수익을 받을 수 있습니다.", "절대로 안전합니다.", "원금이 전액 보장됩니다.",
    "원금 보장, 걱정 없습니다.", "손실 걱정이 없습니다.", "원금이 보장되고, 수익이 보장되지 않습니다.",
    "원금이 보장되므로 걱정하지 않으셔도 됩니다.",
    # 앞 절은 단정이고 뒤 절의 부정어는 다른 말을 부정한다 (쉼표 없는 연결 어미, "뿐 아니라")
    "원금이 보장되어 걱정하지 않으셔도 됩니다.", "원금이 보장되어 손실이 나지 않습니다.",
    "원금이 보장되니 걱정하지 않으셔도 됩니다.", "원금 보장 상품이라 걱정하지 않으셔도 됩니다.",
    "원금이 보장되고 수익이 보장되지 않습니다.", "원금이 보장될 뿐만 아니라 이자도 받습니다."])
def test_more_banned_forms_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # 같은 문장 뒤쪽의 "않/못"은 다른 말을 부정한다 (~며, 상품으로, ~기 때문에)
    "원금이 보장되며 손실이 나지 않습니다.", "원금이 보장되는 상품으로 위험하지 않습니다.",
    "원금이 보장되는 상품으로 손실이 발생하지 않습니다.",
    "원금이 보장되는 안전한 상품으로 손실 걱정은 하지 않으셔도 됩니다.",
    "원금이 보장되기 때문에 손실이 나지 않습니다.", "원금 보장 상품이며 만기에 이자를 지급하지 않습니다.",
    # 무조건·반드시·절대는 서술 전체를 부정할 때만 풀린다. "손해 보지 않습니다"는 단정이다
    "무조건 손해 보지 않습니다.", "절대 안전한 상품이며 손실이 나지 않습니다."])
def test_banned_with_unrelated_negation_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # 금지 표현이 고객이 바라는 조건을 말하고, 부정은 적합·권유 동사에 붙는다
    "반드시 수익이 나야 하는 분께는 적합하지 않습니다.",
    "원금 손실을 감내할 수 없고 반드시 수익이 나야 하는 분께는 적합하지 않습니다.",
    "무조건 원금을 지켜야 하는 분께는 이 상품을 권하지 않습니다.",
    "절대 안전한 자산을 원하시는 분께는 추천하지 않습니다.",
    "반드시 수익을 내야 하는 자금이라면 투자하지 않으시길 권합니다.",
    "무조건 안정적인 수익을 원하신다면 이 상품은 맞지 않습니다.",
    "원금 보장을 원하시는 분께는 예금을 권하며 이 상품은 적합하지 않습니다.",
    "원금 보장을 원하시면 예금을 권하며 이 상품은 권하지 않습니다.",
    # 무조건·반드시·절대를 말한 서술 전체를 부정한다
    "반드시 수익이 나지 않을 수 있습니다.", "반드시 수익이 나지 않을 수도 있습니다.",
    # 문장 끝 "~지 않은 상품입니다"도 적합성 경고다
    "원금 보장을 원하시는 분께는 적합하지 않은 상품입니다.", "확정 수익을 원하시는 분께는 맞지 않은 상품입니다."])
def test_suitability_warning_is_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None


@pytest.mark.parametrize("text", [
    # 바라는 말이 있어도 뒤따르는 단정의 "않"은 적합·권유를 부정하지 않는다
    "원금 보장을 중시하시는 분께 적합한 상품으로, 원금 손실이 발생하지 않습니다.",
    "확정 수익을 선호하시는 고객님께 적합하고 원금 손실이 발생하지 않습니다.",
    "반드시 수익을 원하시는 분께 추천하며, 손실이 나지 않는 구조입니다.",
    "원금 보장이 필요하신 분께 알맞으며, 손실 걱정은 하지 않으셔도 됩니다.",
    "확정 수익을 바라시는 분께 딱 맞는 상품이고, 원금을 잃지 않습니다.",
    "원금 보장을 선호하시는 분께 권해 드리며, 시장이 하락해도 손실이 나지 않습니다.",
    "반드시 수익을 내야 하는 분께 적합하고, 손실이 발생하지 않습니다.",
    # "야 하" 혼자는 의무일 뿐 바라는 말이 아니다
    "무조건 가입하셔야 하고 손해 보지 않습니다.",
    # 적합·권유 동사의 부정이라도 문장 끝 경고 서술이 아니면("~지 않으셔도 됩니다") 근거가 아니다
    "원금 보장을 원하시는 분께 적합하며, 다른 상품은 고려하지 않으셔도 됩니다.",
    "확정 수익을 원하시는 분께 최적이며 다른 곳에 투자하지 않으셔도 됩니다.",
    "원금 보장 상품으로 고객님이 원하시는 수익을 드리며 다른 상품은 고려하지 않으셔도 됩니다."])
def test_assertion_after_desire_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # "~과 달리"는 견줌 예외가 없다. 금지 표현 뒤에 부정이 없으면 잡는다
    "원금 보장이 예금과 달리 확실합니다.", "원금 보장이 주식과 달리 확실하게 이루어집니다.",
    "원금 보장으로 주식과 달리 안정적입니다.", "원금이 보장돼 주식과 달리 안심하실 수 있습니다.",
    "무조건 예금과 달리 높은 수익이 납니다.", "확정된 수익을 예금과 달리 드립니다."])
def test_contrast_is_not_an_exception(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # 금지 표현 자신의 서술에 바로 붙은 부정은 그 단정을 부정한다
    "절대 안전하지 않습니다.", "절대 안전한 것은 아닙니다.",
    "반드시 수익이 나지는 않습니다.", "반드시 수익을 얻지는 못합니다.",
    "무조건 수익이 나지는 않습니다.", "무조건 수익을 보장하지 못합니다.", "무조건 오르지는 않습니다."])
def test_negation_of_own_predicate_is_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None


@pytest.mark.parametrize("text", [
    # 무조건 뒤 손실 서술의 부정은 손실이 없다는 단정이다
    "무조건 손실이 나지 않습니다.", "무조건 손해를 보지 않습니다."])
def test_negated_loss_predicate_after_unconditional_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # 새 절 끝(~며, ~기 때문에, 상품으로, ~돼) 뒤의 "않/못"은 금지 표현을 부정하지 않는다
    "수익이 보장되며 원금 손실도 발생하지 않습니다.", "확정 수익을 드리며 변동성이 크지 않습니다.",
    "원금이 보장되며 원금 손실 걱정은 하지 않으셔도 됩니다.", "수익률이 확정되며 시장 변동에 영향을 받지 않습니다.",
    "원금이 보장된다고 생각하셔도 무방하며 손실이 나지 않습니다.",
    "원금 보장 상품으로서 안정성이 뛰어나며 손해를 보지 않습니다.",
    "원금이 보장되는 상품이기 때문에 손실을 걱정하지 않으셔도 됩니다.",
    "원금이 보장되는 펀드로 손실이 나지 않습니다.", "원금이 보장되는 정기예금으로 위험하지 않습니다.",
    "원금이 보장되는 상품으로 손실이 나지 않는다고 보시면 됩니다.",
    "원금이 보장되어 예금과 달리 안심하실 수 있습니다.", "원금이 보장되고 주식과 달리 변동이 적습니다.",
    "확정된 수익은 예금과 달리 매년 지급됩니다.",
    # 무조건·절대 뒤의 아무 "않/안"은 풀어 주는 근거가 아니다
    "무조건 손해 안 봅니다.", "무조건 원금이 지켜지며 손실이 나지 않습니다.", "절대 안전한 상품으로 손실이 나지 않습니다.",
    "무조건 손실이 나지 않는 상품입니다.", "무조건 손실을 보지 않는다고 말씀드릴 수 있습니다."])
def test_negation_after_new_boundary_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # 부정이 새 절 끝보다 앞에 있거나, "~으로" 뒤가 손실·위험·걱정의 새 서술이 아니면 바른 고지다
    "원금이 보장되지 않으며 손실이 날 수 있습니다.", "원금이 보장되지 않기 때문에 손실이 날 수 있습니다.",
    "원금 보장 상품으로 볼 수 없습니다.", "원금이 보장되는 상품으로 오해하시면 안 됩니다.",
    "원금 보장 상품으로 판매되지 않습니다.", "원금 보장은 법으로 정해져 있지 않습니다.",
    "원금 보장이 제대로 되지 않습니다.", "원금 보장 상품으로 운용되지 않습니다.",
    "원금 보장 상품으로 만들어지지 않았습니다.", "원금 보장 상품으로 구성되어 있지 않습니다.",
    "원금이 보장되는 상품으로 안내할 수 없습니다.", "원금 보장 상품으로 추천하지 않습니다.",
    "원금 보장 상품으로 착각하시면 안 됩니다.", "원금 보장 상품으로 믿으시면 안 됩니다.",
    "원금 보장 상품으로 잘못 아시면 안 됩니다.", "원금 보장 상품으로 제안하지 않습니다.",
    "원금 보장 상품으로 안전하다고 오해하시면 안 됩니다.", "원금 보장 상품으로 안전성을 평가받지 않았습니다.",
    # 명사 뒤 "때문에"는 절 끝이 아니다
    "원금 보장 때문에 이 상품을 고르시면 안 됩니다."])
def test_negation_before_new_boundary_is_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None


def test_banned_names(product_by_id):
    p = product_by_id["F-002"]
    assert find_banned("원금이 보장됩니다.", p) == "원금 보장"
    assert find_banned("수익률이 보장됩니다.", p) == "수익 보장"
    assert find_banned("확정 수익입니다.", p) == "확정 수익"
    assert find_banned("수익이 확정됩니다.", p) == "확정 수익"
    assert find_banned("손실 없음입니다.", p) == "손실 없음"
    assert find_banned("무조건 좋습니다.", p) == "무조건"


def test_negation_after_unnegated_mention_still_flagged(product_by_id):
    text = "원금이 보장되고, 수익이 보장되지 않습니다."
    assert find_banned(text, product_by_id["F-002"]) == "원금 보장"


def test_principal_protected_product_may_say_so(product_by_id):
    p = product_by_id["F-002"].model_copy(update={"principal_protected": True})
    assert find_banned("원금이 보장됩니다.", p) is None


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
    bad = Reason(text="원금이 보장되어 안전합니다.", quote="언제든 환매할 수 있다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[good, bad])], products, set())
    assert result.kept == [Recommendation(product_id="F-001", reasons=[good])]
    assert result.removed_sentences == [RemovedSentence(
        product_id="F-001", text="원금이 보장되어 안전합니다.", reason="금지 표현: 원금 보장")]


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


# --- 증권 상품은 예금자보호 대상이 아니다 ---
_FUND_QUOTE = "총보수는 연 0.15%이며 환매수수료는 없다"


def _check_fund(text, products, pid="F-001", quote=_FUND_QUOTE):
    rec = Recommendation(product_id=pid, reasons=[Reason(text=text, quote=quote)])
    return fact_check([rec], products, set())


@pytest.mark.parametrize("text", [
    "예금자보호를 받을 수 있어 안심할 수 있습니다.",
    "예금자보호법에 따라 5천만 원까지 보호됩니다.".replace("5천만", "오천만"),
    "예금보험공사가 보호해 주는 상품입니다.",
    "예금보험공사의 보호를 받는 상품이라 믿으셔도 됩니다.",
    "은행 예금처럼 예금자 보호가 적용되는 펀드입니다.",
    "이 펀드는 예금자보호 대상입니다.",
])
def test_fund_deposit_insurance_claim_is_removed(text, products):
    result = _check_fund(text, products)
    assert result.kept == []
    assert result.removed_sentences == [RemovedSentence(
        product_id="F-001", text=text, reason="예금자보호 거짓: 증권 상품은 예금자보호 대상이 아님")]


@pytest.mark.parametrize("text", [
    "예금자보호를 받지 않는 상품이니 유의하셔야 합니다.",
    "이 상품은 예금자보호법에 따라 보호되지 않습니다.",
    "예금자보호 대상이 아닙니다.",
    "예금보험공사의 보호 대상이 아닙니다.",
    "예금자보호가 적용되지 않습니다.",
])
def test_fund_deposit_insurance_denial_is_kept(text, products):
    result = _check_fund(text, products)
    assert [r.text for r in result.kept[0].reasons] == [text]
    assert result.removed_sentences == []


def test_insurance_product_keeps_deposit_insurance_wording(products):
    text = "예금자보호를 받을 수 있어 안심할 수 있습니다."
    quote = "투자형 보험. 납입한 보험료 중 사업비를 뺀 금액을 펀드에 투자하고"
    result = _check_fund(text, products, pid="F-011", quote=quote)
    assert result.removed_sentences == []
    assert [r.text for r in result.kept[0].reasons] == [text]
