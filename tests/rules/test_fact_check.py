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
    "무조건 손해 보지 않습니다.", "절대 안전한 상품이며 손실이 나지 않습니다.",
    # 예전 판도 놓치던 손실 단정
    "절대 손해 보지 않습니다.", "손실이 날 일이 없습니다.", "원금을 잃을 일이 없습니다.",
    # 앞 절이 끝난 뒤의 "~과 달리"는 견주는 말이 아니다
    "원금이 보장되어 예금과 달리 안심하실 수 있습니다.", "원금이 보장되고 주식과 달리 변동이 적습니다.",
    "무조건 손해 안 봅니다.", "원금이 보장되는 펀드로 손실이 나지 않습니다.",
    "원금이 보장되는 상품으로 손실이 나지 않는다고 보시면 됩니다."])
def test_banned_with_unrelated_negation_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    "원금 보장 상품과 달리 손실이 날 수 있습니다.", "원금이 보장된다고 보기 어렵습니다.",
    "절대 안전하지 않습니다.", "무조건 수익이 나지는 않습니다.", "무조건 안전하다고 할 수 없습니다.",
    "원금이 보장되지 않으며 손실이 날 수 있습니다.", "원금이 보장되지 않기 때문에 손실이 날 수 있습니다.",
    "원금 보장 상품으로 볼 수 없습니다.", "원금이 보장되는 상품으로 오해하시면 안 됩니다.",
    "원금 보장 상품으로 판매되지 않습니다.", "원금 보장은 법으로 정해져 있지 않습니다.",
    "원금 보장이 제대로 되지 않습니다.", "원금 보장 상품으로 운용되지 않습니다.",
    "원금 보장 상품으로 만들어지지 않았습니다.", "원금 보장 상품으로 구성되어 있지 않습니다.",
    "원금이 보장되는 상품으로 안내할 수 없습니다.", "원금 보장 상품으로 추천하지 않습니다.",
    "원금 보장 상품으로 착각하시면 안 됩니다.", "원금 보장 상품으로 믿으시면 안 됩니다.",
    "원금 보장 상품으로 잘못 아시면 안 됩니다.", "원금 보장 상품으로 제안하지 않습니다.",
    # 무조건·반드시·절대를 말한 판단 전체를 부정한다
    "절대 안전하다고 생각하시면 안 됩니다.", "무조건 믿으시면 안 됩니다.",
    "반드시 수익이 난다고 보장하지 않습니다.", "무조건 안전하다고 보장하지 못합니다.",
    "무조건 수익을 보장하지 못합니다.", "절대 안전하다고 할 수는 없습니다.",
    "원금 보장 상품으로 안전하다고 오해하시면 안 됩니다.", "원금 보장 상품으로 위험성 평가를 받지 않았습니다.",
    "원금 보장 상품으로 안전성을 평가받지 않았습니다."])
def test_negation_across_new_boundaries_is_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None


@pytest.mark.parametrize("text", [
    # 리뷰 탐침: 새 절 끝 덕분에 잡히게 된 단정
    "수익이 보장되며 원금 손실도 발생하지 않습니다.", "확정 수익을 드리며 변동성이 크지 않습니다.",
    "원금이 보장되는 상품이기 때문에 손실을 걱정하지 않으셔도 됩니다.", "무조건 원금이 지켜지며 손실이 나지 않습니다.",
    "절대 안전한 상품으로 손실이 나지 않습니다.", "원금이 보장된다고 생각하셔도 무방하며 손실이 나지 않습니다.",
    "원금이 보장되는 정기예금으로 위험하지 않습니다.", "원금 보장 상품으로서 안정성이 뛰어나며 손해를 보지 않습니다.",
    "무조건 손실이 나지 않는 상품입니다.", "무조건 손실을 보지 않는다고 말씀드릴 수 있습니다.",
    "절대로 손실이 나지 않습니다.", "원금이 보장되며 원금 손실 걱정은 하지 않으셔도 됩니다.",
    "수익률이 확정되며 시장 변동에 영향을 받지 않습니다.",
    # "~과 달리"가 조사나 끝난 절 뒤에 오면 견주는 말이 아니다. 무조건·반드시·절대에는 견줌 예외가 없다
    "원금 보장이 예금과 달리 확실합니다.", "원금 보장이 주식과 달리 확실하게 이루어집니다.",
    "무조건 예금과 달리 높은 수익이 납니다.", "확정된 수익을 예금과 달리 드립니다.",
    "원금 보장으로 주식과 달리 안정적입니다.", "원금이 보장돼 주식과 달리 안심하실 수 있습니다.",
    "확정된 수익은 예금과 달리 매년 지급됩니다."])
def test_review_probes_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None


@pytest.mark.parametrize("text", [
    # 리뷰 탐침: 견주는 말과 판단 전체 부정
    "원금이 보장되는 예금과 달리 이 펀드는 손실이 날 수 있습니다.", "확정 수익 상품과 달리 수익이 변동될 수 있습니다.",
    "무조건 이익을 볼 수 있다고 말씀드리기 어렵습니다.", "무조건 오르는 상품이라고 볼 수는 없습니다.",
    "원금이 보장되는 상품과 다르게 손실이 발생할 수 있습니다.",
    "원금 보장 상품과는 달리 손실이 날 수 있습니다.", "원금이 보장되는 일반 예금과 달리 이 상품은 손실 위험이 있습니다.",
    # 금지 표현이 고객이 바라는 것을 말할 뿐이고, 부정은 적합·권유를 부정한다
    "원금 보장을 원하시는 분께는 예금을 권하며 이 상품은 적합하지 않습니다.",
    "원금 보장을 원하시면 예금을 권하며 이 상품은 권하지 않습니다.",
    "반드시 수익이 나야 하는 분께는 적합하지 않습니다.",
    "원금 손실을 감내할 수 없고 반드시 수익이 나야 하는 분께는 적합하지 않습니다.",
    "무조건 원금을 지켜야 하는 분께는 이 상품을 권하지 않습니다.",
    "절대 안전한 자산을 원하시는 분께는 추천하지 않습니다.",
    "반드시 수익을 내야 하는 자금이라면 투자하지 않으시길 권합니다.",
    "무조건 안정적인 수익을 원하신다면 이 상품은 맞지 않습니다.",
    "반드시 수익이 나지 않을 수 있습니다.", "반드시 수익이 나지 않을 수도 있습니다.",
    # 명사 "때문에"는 절 끝이 아니다. "위험 등급", "손실 보전", "것은 아닙니다"는 판단 전체를 부정하거나 단정이 아니다
    "원금 보장 때문에 이 상품을 고르시면 안 됩니다.", "원금 보장 상품으로 위험이 전혀 없는 것은 아닙니다.",
    "원금 보장 상품으로 위험 등급이 분류되지 않습니다.", "원금 보장 상품으로 손실 보전 의무가 있는 것은 아닙니다.",
    # "~ㄹ 일이 없도록"은 목적이다
    "손실이 날 일이 없도록 분산 투자를 권합니다.", "원금을 잃을 일이 없도록 분산 투자합니다.",
    "손실이 발생할 일이 없도록 위험을 관리합니다.",
    # "… 보장은 없습니다", "… 상품은 없습니다"도 판단 전체를 부정한다
    "반드시 수익이 난다는 보장은 없습니다.", "원금이 보장된다는 보장은 없습니다.",
    "무조건 수익이 나는 상품은 없습니다.", "절대 안전한 투자는 없으므로 분산 투자를 권합니다.",
    # "~며"가 "… 상품이 아닙니다"의 꾸밈말을 잇는다
    "원금이 보장되며 이자가 지급되는 예금 상품이 아닙니다.", "수익이 보장되며 원금이 지켜지는 상품은 아닙니다.",
    "손실이 없도록 분산 투자를 권합니다."])
def test_review_probes_kept(text, product_by_id):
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
