"""상품 자료 밖의 금융 상식에 답하기(agents/general.py). 근거가 없어도 답하되, 상품 이야기는 하지 않는다."""
import pytest

from agents.general import GENERAL_SYSTEM_PROMPT, explain_general
from agents.llm import FakeLLM
from core.models import Term

FEE = Term(word="보수", meaning="펀드를 굴리고 관리해 주는 값으로 펀드에서 해마다 떼는 돈.", source="우체국 금융용어사전, 직접 고침")
DURATION = Term(word="듀레이션", meaning="채권에 투자한 돈을 돌려받는 데 걸리는 평균 기간.", source="우체국 금융용어사전")
MANAGER = "펀드 매니저는 여러 사람의 돈을 모아 대신 투자하는 전문가입니다."


def test_what_the_model_knows_goes_out_as_it_is():
    llm = FakeLLM([{"found": "있는 말", "text": f" {MANAGER} "}])
    got = explain_general("펀드 매니저가 뭐예요?", [FEE, DURATION], llm)
    assert got == MANAGER
    [call] = llm.calls
    assert call["system"] == GENERAL_SYSTEM_PROMPT and "펀드 매니저가 뭐예요?" in call["user"]


@pytest.mark.parametrize("told", [{"found": "답할 것이 아님", "text": ""}, {"found": "없는 말", "text": "짐작한 뜻입니다."}, {"found": "있는 말", "text": " "}, "not json"])
def test_it_says_nothing_when_the_model_does_not_know(told):
    assert explain_general("앞으로 오를까요?", [FEE], FakeLLM([told] * 2)) is None


def test_the_word_list_is_read_for_the_words_the_customer_said():
    """상품 글에 없는 낱말이라도 고객이 말했으면 풀이를 읽는다. 전에는 상품 글에 나온 낱말만 읽었다."""
    llm = FakeLLM([{"found": "있는 말", "text": "해마다 떼는 비용입니다."}])
    explain_general("총 보수가 무슨 뜻이에요?", [FEE, DURATION], llm)
    assert FEE.meaning in llm.calls[0]["user"] and DURATION.meaning not in llm.calls[0]["user"]


def test_facts_that_change_come_from_the_word_list_even_when_not_named():
    llm = FakeLLM([{"found": "있는 말", "text": "1억 원까지 돌려받습니다."}])
    explain_general("은행이 망해도 돌려받아?", [FEE, Term(word="예금자보호", meaning="1인당 1억 원까지 보호한다.", source="직접 씀")], llm)
    assert "1인당 1억 원까지" in llm.calls[0]["user"] and FEE.meaning not in llm.calls[0]["user"]


def test_the_model_is_told_to_keep_away_from_products_and_forecasts():
    for words in ("특정 상품", "바뀔 수 있는 숫자", "사도 되는지"):
        assert words in GENERAL_SYSTEM_PROMPT


def test_the_model_first_says_whether_the_word_exists():
    """바로 답하게 하니 없는 낱말 12개 중 7개의 뜻을 지어냈다."""
    assert GENERAL_SYSTEM_PROMPT.index("found를 고르세요") < GENERAL_SYSTEM_PROMPT.index("text에 답을")
    assert "뜻을 짐작해서 풀지 마세요" in GENERAL_SYSTEM_PROMPT


def test_who_and_what_are_told_apart():
    """"펀드 매니저가 누구예요?"는 낱말의 뜻이 아니라 상품의 사실을 묻는다. 뜻풀이로 답하면 이름이 자료에 없다는 말을 못 듣는다."""
    assert "누구예요?" in GENERAL_SYSTEM_PROMPT and "그 상품의 사실을 묻는 말" in GENERAL_SYSTEM_PROMPT
