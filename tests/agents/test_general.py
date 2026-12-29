"""상품 자료 밖의 금융 상식에 답하기(agents/general.py). 근거가 없어도 답하되, 상품 이야기는 하지 않는다."""
import pytest

from agents.general import GENERAL_SYSTEM_PROMPT, explain_general
from agents.llm import FakeLLM

MANAGER = "펀드 매니저는 여러 사람의 돈을 모아 대신 투자하는 전문가입니다."


def test_what_the_model_knows_goes_out_as_it_is():
    llm = FakeLLM([{"found": "있는 말", "text": f" {MANAGER} "}])
    got = explain_general("펀드 매니저가 뭐예요?", llm)
    assert got == MANAGER
    [call] = llm.calls
    assert call["system"] == GENERAL_SYSTEM_PROMPT and "펀드 매니저가 뭐예요?" in call["user"]


@pytest.mark.parametrize("told", [{"found": "답할 것이 아님", "text": ""}, {"found": "없는 말", "text": "짐작한 뜻입니다."}, {"found": "있는 말", "text": " "}, "not json"])
def test_it_says_nothing_when_the_model_does_not_know(told):
    assert explain_general("앞으로 오를까요?", FakeLLM([told] * 2)) is None


def test_facts_that_must_not_be_wrong_are_shown_every_time():
    """AI는 예금 보호를 옛 한도 5,000만 원으로, 1등급을 가장 안전한 등급으로 기억했다."""
    llm = FakeLLM([{"found": "있는 말", "text": MANAGER}])
    explain_general("펀드 매니저가 뭐예요?", llm)
    for words in ("1억 원까지", "1등급이 가장 위험", "빚을 갚는 데 쓰이지 않는다", "더 물어내지는 않는다"):
        assert words in llm.calls[0]["user"], words
