"""상품 자료 밖의 금융 상식에 답한다(결정 기록 1-15).

상품에 대한 말은 근거가 있어야 나가지만(agents/explain.py), 낱말의 뜻이나 금융의 원리는 AI가 아는 것으로 답한다. 틀릴 수 있어서 화면에 상식이라고 표시한다.
상품 글은 보여 주지 않는다. 보여 주면 근거를 확인하지 않은 상품 이야기가 섞인다.
"""
from typing import Literal

from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError
from core.models import Term

GENERAL_SYSTEM_PROMPT = (
    "당신은 금융상품 상담원입니다. 고객이 금융 낱말의 뜻이나 금융 상식을 묻습니다.\n"
    "고객은 세상에 없는 낱말을 물을 때가 많습니다. 먼저 found를 고르세요.\n"
    "- 있는 말: 금융 사전, 교과서, 뉴스에 그 말 그대로 실려 있어 뜻을 정확히 안다. 왜 그런지, 무엇이 다른지, 언제 하는지, 좋은 것인지처럼 금융의 원리나 관례를 물었고 누구에게나 맞는 답을 알 때도 여기에 든다. 사람마다 다르거나 정해져 있지 않으면 그렇다고 답하면 된다.\n"
    "- 없는 말: 그 말 그대로는 본 적이 없다. 아는 낱말을 이어 붙인 것처럼 보여도 여기에 든다. 뜻을 짐작해서 풀지 마세요.\n"
    "- 답할 것이 아님: 추천받은 상품의 사실을 묻는다. 고객은 방금 펀드를 추천받았으므로 \"누구예요?\", \"어디예요?\", \"언제예요?\", \"얼마예요?\"는 낱말의 뜻이 아니라 그 상품의 사실을 묻는 말이다. 이름을 말한 상품이나 회사에 대해 묻거나, 앞으로 오를지, 지금 사도 되는지, 이 고객이 얼마를 넣을지 묻거나, 숫자 하나가 답인데 그 숫자가 자주 바뀌거나, 금융에 대한 물음이 아니다.\n"
    "틀린 설명을 들은 고객은 돈을 잃을 수 있습니다. 조금이라도 짐작이 섞이면 없는 말을 고르세요.\n"
    "있는 말일 때만 text에 답을 쓰고, 나머지면 빈 글로 두세요. 금융을 잘 모르는 고객도 알아듣게 쉬운 말로, \"~합니다\"로 끝나는 한두 문장으로 쓰세요. 낱말 풀이가 있으면 그 뜻을 따르세요.\n"
    "누구에게나 맞는 일반적인 이야기만 하세요. 특정 상품, 회사, 사람에 대한 말과 한도, 세율, 금리처럼 바뀔 수 있는 숫자는 쓰지 마세요.\n"
    "JSON으로만 답하세요."
)


class General(BaseModel):
    text: str
    words: list[Term]   # 답하면서 읽은 낱말 풀이


class _Told(BaseModel):   # 있는 말인지 먼저 고르게 한다. 바로 쓰게 했더니 없는 낱말의 뜻도 지어냈다
    found: Literal["있는 말", "없는 말", "답할 것이 아님"]
    text: str


def explain_general(question: str, terms: list[Term], llm: LLM) -> General | None:
    """모르거나 답하면 안 되는 물음이면 None."""
    asked = "".join(question.split())
    words = [term for term in terms if "".join(term.word.split()) in asked]
    prompt = "\n\n".join(["[낱말 풀이]\n" + ("\n".join(f"{t.word}: {t.meaning}" for t in words) or "없음"), f"[고객이 물은 말]\n{question}"])
    try:
        told = llm.chat_json(GENERAL_SYSTEM_PROMPT, prompt, _Told)
    except LLMOutputError:
        return None
    return General(text=told.text.strip(), words=words) if told.found == "있는 말" and told.text.strip() else None
