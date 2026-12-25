"""정하기 전의 이해 확인에서 뜻을 읽는 일. 질문을 고르고 맞았는지 보는 것은 app/quiz.py와 app/chat.py가 한다."""
from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError
from rules.fact_check import extract_numbers, hanja_in

MAX_MOMENT = 40   # 글자. 이보다 길면 버튼에 넣기 어렵다

MOMENT_SYSTEM_PROMPT = (
    "당신은 금융상품 설명의 문장을 읽고, 고객이 어떤 때 손해를 볼 수 있는지를 짧은 말로 줄이는 도구입니다.\n"
    "- when: \"비가 올 때\"처럼 \"때\"로 끝나는 스무 글자 안팎의 쉬운 말로 쓰세요. "
    "문장에 적힌 것만 쓰고 짐작하지 마세요. 어떤 때인지 문장에 적혀 있지 않으면 빈 글로 두세요.\n"
    "JSON으로만 답하세요."
)

CHOICE_SYSTEM_PROMPT = (
    "당신은 고객의 답이 보기 가운데 몇 번인지 가리는 도구입니다.\n"
    "- choice: 고객의 말과 뜻이 같은 보기의 번호를 쓰세요. 모르겠다는 말은 모르겠다는 보기를 고른 것입니다. "
    "상품에 대해 묻는 말, 다른 상품으로 바꾸거나 다시 찾아 달라는 말, 그만두겠다는 말처럼 물은 것에 대한 답이 아니면 0을 쓰세요.\n"
    "고객의 답이 맞는지 틀리는지는 말하지 마세요.\n"
    "JSON으로만 답하세요."
)


class _Moment(BaseModel):
    when: str


class _Choice(BaseModel):
    choice: int


def loss_moment(loss: str, llm: LLM) -> str | None:
    """손해 문장에서 "금리가 오를 때" 같은 말을 뽑는다. 줄인 말이 문장과 뜻이 같은지는 코드가 알 수 없다."""
    try:
        when = llm.chat_json(MOMENT_SYSTEM_PROMPT, f"문장: {loss}", _Moment).when.strip()
    except LLMOutputError:
        return None
    usable = when.endswith("때") and len(when) <= MAX_MOMENT and not hanja_in(when) and set(extract_numbers(when)) <= set(extract_numbers(loss))
    return when if usable else None


def read_choice(text: str, question: str, options: list[str], llm: LLM) -> int | None:
    """고른 보기의 자리(0부터). 보기를 고른 말이 아니면 None."""
    prompt = "\n".join([f"물은 것: {question}", "보기:", *(f"{n}. {option}" for n, option in enumerate(options, 1)), f"고객의 말: {text}"])
    try:
        choice = llm.chat_json(CHOICE_SYSTEM_PROMPT, prompt, _Choice).choice
    except LLMOutputError:
        return None
    return choice - 1 if 1 <= choice <= len(options) else None
