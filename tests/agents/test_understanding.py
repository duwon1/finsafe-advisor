"""이해 확인에서 AI가 맡는 일(agents/understanding.py): 손해 문장을 짧게 줄이기, 말로 한 답을 보기로 읽기."""
import pytest

from agents.llm import FakeLLM
from agents.understanding import loss_moment, read_choice

LOSS = "원금이 보장되지 않으며, 금리가 오르면 채권 가격이 내려 손실이 발생할 수 있다."
OPTIONS = ["금리가 오를 때", "손해 볼 일이 없어요", "잘 모르겠습니다"]


def test_when_money_can_be_lost_is_said_in_a_few_words():
    llm = FakeLLM([{"when": " 금리가 오를 때 "}])
    assert loss_moment(LOSS, llm) == "금리가 오를 때" and LOSS in llm.calls[0]["user"]


@pytest.mark.parametrize("when", [
    "",                                    # 문장에 언제인지 적혀 있지 않다
    "금리가 2% 오를 때",                   # 원문에 없는 숫자
    "金利가 오를 때",
    "금리가 오르면 손해를 봐요",           # "때"로 끝나지 않으면 보기와 다음 말이 어색해진다
    "금리가 아주 많이 오르고 그래서 채권 가격이 내리고 회사도 어려워져서 손실이 날 때",
])
def test_words_that_cannot_be_used_are_dropped(when):
    assert loss_moment(LOSS, FakeLLM([{"when": when}])) is None


def test_an_answer_that_cannot_be_read_is_no_moment():
    assert loss_moment(LOSS, FakeLLM(["not json"])) is None


@pytest.mark.parametrize("answer, index", [({"choice": "가"}, 0), ({"choice": "다"}, 2), ({"choice": "없음"}, None), ("not json", None)])
def test_a_spoken_answer_is_read_as_one_of_the_options(answer, index):
    llm = FakeLLM([answer])
    assert read_choice("이자율이 뛰면요?", "어떤 때 손해를 볼 수 있을까요?", OPTIONS, llm) == index
    assert "가. 금리가 오를 때" in llm.calls[0]["user"] and "이자율이 뛰면요?" in llm.calls[0]["user"]
    assert "상품의 번호" in llm.calls[0]["system"]   # "2번으로 할게요"의 2번은 보기가 아니다
