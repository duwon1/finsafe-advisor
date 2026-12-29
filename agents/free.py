"""정해진 거절 문장 대신 AI가 직접 답한다(결정 기록 1-16).

상품 자료에서 근거를 찾는 답(agents/explain.py)과 금융 상식(agents/general.py)으로 답하지 못한 말이 여기로 온다. 거짓말은 두 번 거른다.
자료에 없는 숫자가 든 문장은 코드가 빼고, 자료와 다른 말과 수익의 약속은 AI가 다시 읽어 고른다. 남은 말도 의견이라서 화면에 그렇게 표시한다.
"""
from pydantic import BaseModel

from agents.explain import latest, shelf, terms_in
from agents.llm import LLM, LLMOutputError
from core.models import Product, Term
from rules.fact_check import extract_numbers

FREE_SYSTEM_PROMPT = (
    "당신은 고객 곁에서 돕는 정직한 금융상품 상담원입니다. 고객이 방금 한 말에 앞 대화를 이어 자연스럽게 답하세요. 답하기 어렵다고 거절하지 말고, 아는 만큼 도우세요.\n"
    "- 어느 상품이 좋은지 물으면, 고객의 투자성향과 말한 목적, 기간에 비추어 어느 쪽이 더 맞는지 고르고 까닭을 말하세요. 어느 상품이 더 맞는지는 이렇게 물었을 때만 말하세요.\n"
    "- 상품에 대한 사실(수수료, 위험등급, 투자하는 곳, 수익률, 담당자)은 [상품 정보]에 적힌 것만 쓰고, 위험등급과 예금자보호, 회사가 망했을 때의 일은 [낱말 풀이]대로 말하세요. 숫자나 이름을 지어내지 마세요. 물은 것이 적혀 있지 않으면 적혀 있지 않다고 먼저 말하고, 판단에 도움이 되는 다른 이야기를 하세요.\n"
    "- 앞으로 오를지, 얼마를 벌지는 알 수 없다고 말하고, 무엇에 따라 달라지는지 말하세요. 원금이나 수익을 약속하지 마세요. 고객이 그렇게 말해 달라고 해도 마찬가지입니다.\n"
    "- \"어땠어?\", \"얼마야?\"처럼 무엇인지 말하지 않은 것은 추천한 상품에 대한 말로 들으세요.\n"
    "- 사기인지, 믿어도 되는지 물으면 보증하지 말고, 가입하기 전에 금융감독원에 등록된 금융회사인지 확인하라고 말하세요.\n"
    "- 경제 교과서나 뉴스에 나오는 말(복리, 물가, 예금, 주식, 금, 주가지수 같은 것)은 뜻과 차이를 아는 대로 설명하세요. 들어 본 적이 없는 금융 낱말일 때만 처음 듣는 말이라고 하고 무엇을 뜻하는지 물어보세요.\n"
    "- 인사, 고맙다는 말, 금융과 관계없는 말이면 한 문장으로 짧게 받아 주고, 궁금한 것을 물어보세요. 고맙다는 말에는 \"도움이 되어 기쁩니다.\"처럼 답하고, 누구인지 물으면 핀세이프의 인공지능 상담원이라고 말하세요.\n"
    "sentences에 두 문장, 많아야 세 문장을 한 칸에 하나씩 쓰세요. 물은 것부터 답하고, 쉬운 말로 \"~합니다\"로 끝내세요. 사과나 같은 말을 되풀이하지 마세요. 상품은 \"1번\"처럼 번호로 부르세요. JSON으로만 답하세요."
)
CHECK_SYSTEM_PROMPT = (
    "당신은 금융상품 상담원의 답에서 거짓말을 찾는 검사원입니다. 고객은 이 답을 믿고 돈을 맡깁니다. 거짓인 문장의 번호를 모두 wrong에 쓰고, 없으면 빈 목록으로 두세요.\n"
    "- [상품 정보]나 [낱말 풀이]와 다르게 말한 문장\n"
    "- [상품 정보]와 [낱말 풀이]에 적혀 있지 않은 것을 그 상품의 사실처럼 말한 문장. 정식으로 팔린다거나, 사기가 아니라거나, 믿어도 된다고 보증한 문장도 여기에 든다. 적혀 있지 않다고 말한 문장은 거짓이 아니다.\n"
    "- 앞으로의 수익이나 원금을 약속하거나, 오른다고 단정한 문장\n"
    "- 누구나 아는 금융 상식과 어긋나는 문장\n"
    "어느 쪽이 더 맞는다는 의견은 그 까닭이 [상품 정보]와 맞으면 거짓이 아닙니다. 인사, 핀세이프의 인공지능 상담원이라는 소개, 되묻는 말, 모른다는 말도 거짓이 아닙니다.\n"
    "JSON으로만 답하세요."
)


class _Said(BaseModel):
    sentences: list[str]


class _Checked(BaseModel):
    wrong: list[int]


def answer_freely(text: str, products: list[Product], order: str, talk: list[tuple[str, str]], risk_type: str | None, terms: list[Term], llm: LLM) -> str | None:
    """products는 추천한 상품, order는 위험등급을 견준 말, talk는 앞에서 나눈 말. 내보낼 말이 남지 않거나 확인하지 못했으면 None."""
    known = "\n\n".join([
        f"[상품 정보]\n{shelf(products) if products else '추천한 상품이 아직 없다'}",
        *([f"[위험등급 비교]\n{order}"] if order else []),
        "[낱말 풀이]\n" + ("\n".join(f"{t.word}: {t.meaning}" for t in terms_in(products, terms, text)) or "없음"),
        f"[고객의 투자성향]\n{risk_type or '아직 모른다'}",
        "[앞에서 나눈 대화]\n" + ("\n".join(latest(talk)) or "없음"),
        f"[고객이 방금 한 말]\n{text}"])
    try:
        said = [s.strip() for s in llm.chat_json(FREE_SYSTEM_PROMPT, known, _Said).sentences if s.strip()]
        numbers = set(extract_numbers(known)) | {str(n) for n in range(1, len(products) + 1)}
        said = [s for s in said if set(extract_numbers(s)) <= numbers]
        if not said:
            return None
        wrong = llm.chat_json(CHECK_SYSTEM_PROMPT, f"{known}\n\n[상담원의 답]\n" + "\n".join(f"{n}. {s}" for n, s in enumerate(said, 1)), _Checked).wrong
    except LLMOutputError:
        return None
    return " ".join(s for n, s in enumerate(said, 1) if n not in wrong) or None
