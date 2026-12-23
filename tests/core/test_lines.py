"""PDF에서 뽑은 글처럼 문장 중간에 줄이 바뀐 상품 설명을 고객이 읽을 문장으로 되돌린다(core/lines.py)."""
import pytest

from core.fixtures import load_products
from core.lines import Joiner, split_sentences

WRAPPED = ("투자위험\n"
           "이 투자신탁은 원금이 보장되지 않으므로 투자원금의 손실이 발생할 수 있으며, 그 손\n"
           "실은 투자자가 부담합니다. 환매수수료는 없습니다.\n"
           "- 금리가 오르면 채권의 값이 떨어져 기준가격이 내려갈 수 있습니다\n"
           "- 환율이 바뀔 수 있습니다")


def test_a_sentence_goes_on_over_a_wrapped_line():
    assert split_sentences(WRAPPED)[1] == ("이 투자신탁은 원금이 보장되지 않으므로 투자원금의 손실이 발생할 수 있으며, 그 손\n"
                                           "실은 투자자가 부담합니다.")


def test_heading_and_list_items_stand_alone():
    sentences = split_sentences(WRAPPED)
    assert sentences[0] == "투자위험"
    assert sentences[-2:] == ["- 금리가 오르면 채권의 값이 떨어져 기준가격이 내려갈 수 있습니다", "- 환율이 바뀔 수 있습니다"]


def test_a_blank_line_ends_a_sentence():
    assert split_sentences("가나다라마바사아자차카타파하\n\n가나다라마바사아자차카타파하") == ["가나다라마바사아자차카타파하"] * 2


def test_a_point_inside_a_number_is_not_the_end():
    assert split_sentences("보수는 연 0.22%이다. 수수료는 없다.") == ["보수는 연 0.22%이다.", "수수료는 없다."]


def test_text_without_line_breaks_is_split_as_before():
    for product in load_products():
        assert " ".join(split_sentences(product.description)) == " ".join(product.description.split())


def test_joiner_puts_a_cut_word_back_together_and_keeps_words_apart():
    seen = ["투자원금의 손실은 모두 투자자가 부담합니다.", "발생하는 손실은 투자자가 부담합니다.", "투자자가 부담하는 보수가 있습니다."]
    join = Joiner(seen).join
    assert join("발생한 손\n실은 투자자가") == "발생한 손실은 투자자가"
    assert join("손실은 투자자가\n부담합니다.") == "손실은 투자자가 부담합니다."


def test_joiner_keeps_text_on_one_line_as_it_is():
    assert Joiner([]).join("손실이 날 수 있다.") == "손실이 날 수 있다."


def test_joiner_separates_words_it_has_never_seen():
    assert Joiner([]).join("처음 보는\n낱말") == "처음 보는 낱말"


def test_a_rather_short_line_still_goes_on():
    """좁은 칸에서 뽑힌 줄이다. 아주 짧은 줄만 제목으로 본다."""
    text = "이 투자신탁은 주로 국내에서 발행되어 거래되는 채권에 투자하고 나머지는 단기 상품에 투자합니다\n기준가격이 떨어질 수 있으므로\n손실이 날 수 있습니다."
    assert split_sentences(text)[1] == "기준가격이 떨어질 수 있으므로\n손실이 날 수 있습니다."


def test_a_number_with_a_point_does_not_start_a_list():
    text = "이 투자신탁의 총보수는 순자산의 연 평균 가액을 기준으로 하여 해마다\n1.5%이고 보수는 바뀔 수 있습니다."
    assert split_sentences(text) == [text]


LONG = "이 상품의 우대 이율은 급여 이체와 자동 이체를 모두 채운 달에만 주며 이율이 "


def test_a_number_cut_at_its_point_stays_whole():
    text = LONG + "연 1.\n5%까지 바뀔 수 있습니다."
    assert split_sentences(text) == [text]
    assert Joiner([]).join(text).endswith("연 1.5%까지 바뀔 수 있습니다.")


@pytest.mark.parametrize("cut, whole", [
    ("투자원금의 손실이 발생할 수 있습니\n다.", "투자원금의 손실이 발생할 수 있습니\n다."),      # 문장의 마지막 글자가 다음 줄로 넘어감
    ("나머지는 채권과 다\n양한 파생상품에 투자합니다.", "나머지는 채권과 다\n양한 파생상품에 투자합니다."),   # 낱말의 첫 글자가 "다"
    ("이는 원금이 보장된다\n는 뜻은 아닙니다.", "이는 원금이 보장된다\n는 뜻은 아닙니다."),          # 끊으면 뜻이 뒤집힌다
])
def test_da_at_the_edge_of_a_line_is_not_always_an_end(cut, whole):
    assert split_sentences(LONG + cut) == [LONG + whole]


def test_korean_letter_items_still_start_a_new_line():
    assert split_sentences("환매할 때 알아 둘 것은 다음과 같고 자세한 것은 투자설명서에 있음\n나. 환매수수료 없음")[0].endswith("투자설명서에 있음")

