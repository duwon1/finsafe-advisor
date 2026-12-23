"""고객 상담 화면: python -m app.ui

왼쪽은 고객과 AI의 대화, 오른쪽은 그 말이 나가기까지의 검사 과정이다. AI가 틀린 말을 쓰면 오른쪽에서 빨간 줄로 지워지고
상품 설명의 원문이 그 자리에 들어온다. AI의 말은 고딕, 상품 설명의 원문은 명조로 써서 누구의 말인지 글씨로 가린다.
"""
import os
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from html import escape

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # 사용 기록을 밖으로 보내지 않는다

import gradio as gr  # noqa: E402

from agents.llm import LLM, OllamaLLM  # noqa: E402
from agents.recommender import MAX_RECOMMENDATIONS  # noqa: E402
from app.chat import STEP_ANSWER, STEP_CHOICE, STEP_STAFF, Card, Chat, Message  # noqa: E402
from app.decision_log import (  # noqa: E402
    STEP_APPROVAL, STEP_EXTRACT, STEP_FACT, STEP_NEEDS, STEP_RECOMMEND, STEP_RISK, STEP_SELF_CHECK, STEP_SUITABILITY, LogEntry)
from core.fixtures import load_customers, load_products  # noqa: E402
from core.models import Product  # noqa: E402

EMPTY_STEPS = "고객이 말을 걸면, AI가 한 말을 어떻게 검사했는지 여기에 차례로 나와요."
SERVER_DOWN = "모델 서버에 연결하지 못했어요. 서버와 OLLAMA_HOST를 확인한 뒤 다시 말씀해 주세요."
EXAMPLES = ["안전하게 굴릴 상품을 찾고 있어요", "퇴직금 3천만 원을 3년 정도 맡기고 싶어요", "원금 보장되는 걸로 주세요",
            "3천만 원으로 주식형 펀드 넣어 줘요", "중간에 빼면 수수료가 있나요?"]
STEP_NAMES = {STEP_RISK: "투자성향", STEP_EXTRACT: "읽은 조건", STEP_SUITABILITY: "투자성향에 맞는 등급만 남김", STEP_RECOMMEND: "AI가 상품을 고름",
              STEP_NEEDS: "꼭 원하는 것", STEP_SELF_CHECK: "AI가 자기 말을 다시 검사", STEP_FACT: "근거 확인", STEP_ANSWER: "질문에 답하고 다시 검사",
              STEP_CHOICE: "고객이 고른 상품", STEP_APPROVAL: "고객 승인", STEP_STAFF: "직원 확인"}


# ---- 그리는 함수 ----

def period(months: int) -> str:
    years, rest = divmod(months, 12)
    return " ".join(part for part in (f"{years}년" if years else "", f"{rest}개월" if rest else "") if part) or "0개월"


def money(won: int) -> str:
    if won < 10000 or won % 10000:
        return f"{won:,}원"
    eok, man = divmod(won // 10000, 10000)
    return " ".join(part for part in (f"{eok}억" if eok else "", f"{man:,}만" if man else "") if part) + " 원"


def _card_html(number: int, card: Card) -> str:
    reasons = []
    for reason in card.reasons:
        if reason.text == reason.quote:   # AI의 말이 아니라 상품 설명의 원문이다
            reasons.append(f'<li><q class="source">{escape(reason.text)}</q></li>')
        else:
            reasons.append(f'<li>{escape(reason.text)}<q class="source">{escape(reason.quote)}</q></li>')
    needs = "".join(f'<li class="{"met" if n.answer == "맞음" else "unmet"}">{escape(n.need)}: {n.answer}</li>' for n in card.needs)
    return (f'<article class="card"><h3>{number}. {escape(card.name)}</h3><p class="grade">{escape(card.grade)}</p>'
            + (f'<ul class="needs">{needs}</ul>' if needs else "") + f'<ul class="reasons">{"".join(reasons)}</ul></article>')


def talk_html(messages: list[Message]) -> str:
    rows = []
    for m in messages:
        who = {"고객": "customer", "AI": "ai", "직원": "staff"}[m.role]
        quote = f'<q class="source">{escape(m.quote)}</q>' if m.quote and m.quote not in m.text else ""
        cards = "".join(_card_html(n, card) for n, card in enumerate(m.cards, 1))
        rows.append(f'<div class="say {who}"><span class="who">{m.role}</span><p>{escape(m.text)}</p>{quote}{cards}</div>')
    return f'<div class="talk" role="log" aria-live="polite">{"".join(rows)}</div>'


def _conditions(found: dict) -> str:
    risk = {"높게": "위험을 감수함", "낮게": "안전하게"}
    parts = [found.get("purpose"), period(found["period_months"]) if found.get("period_months") else None,
             money(found["amount_won"]) if found.get("amount_won") else None, found.get("product_type"),
             risk.get(found.get("risk_preference"))]
    return ", ".join(part for part in parts if part) or "읽은 조건 없음"


def _check_html(check: dict) -> str:
    before, why = escape(check["before"]), escape(check["why"] or "")
    if check["shown"] == "그대로":
        return f'<li class="kept">{before}</li>'
    after = f'<ins class="source">{escape(check["after"])}</ins>' if check["after"] else '<ins class="gone">보여 주지 않음</ins>'
    return f'<li class="fixed"><del>{before}</del>{after}<small>까닭: {why}</small></li>'


def _step_html(entry: LogEntry, names: dict[str, str]) -> str:
    detail, text, extra = entry.detail, entry.result, ""
    if entry.step == STEP_EXTRACT and "conditions" in detail:
        text = _conditions(detail["conditions"])
    elif entry.step in (STEP_SELF_CHECK, STEP_ANSWER):
        text = names.get(detail.get("product_id"), "")
        extra = f'<ul class="checks">{"".join(map(_check_html, detail.get("checks", [])))}</ul>'
        if not detail.get("checks"):
            extra = '<p class="note">상품 정보에 없어서 답하지 않음</p>'
    elif entry.step == STEP_STAFF:
        if entry.result == "확인":
            return f'<li class="step"><h4>{STEP_NAMES[STEP_STAFF]}</h4><span class="stamp">확인</span></li>'
        text = ": ".join(part for part in (entry.result, detail.get("reason")) if part)
    if entry.basis:
        extra += f'<p class="note">{escape(entry.basis)}</p>'
    return f'<li class="step"><h4>{escape(STEP_NAMES.get(entry.step, entry.step))}</h4><p>{escape(text)}</p>{extra}</li>'


def steps_html(steps: list[str | LogEntry], names: dict[str, str]) -> str:
    """steps에는 고객이 한 말(글)과 그 말에 이어진 검사 단계가 차례로 들어 있다."""
    if not steps:
        return f'<div class="steps"><p class="empty">{EMPTY_STEPS}</p></div>'
    rows = [f'<li class="round">{escape(s)}</li>' if isinstance(s, str) else _step_html(s, names) for s in steps]
    return f'<div class="steps"><ol>{"".join(rows)}</ol></div>'


# ---- 화면의 상태와 동작 ----

@dataclass
class Session:
    chat: Chat
    steps: list[str | LogEntry] = field(default_factory=list)
    added: int = 0


def make_product(number: int, name: str, category: str, kind: str, grade: str, protected: bool, description: str) -> Product:
    name, kind, description = name.strip(), kind.strip(), description.strip()
    if not (name and kind and description):
        raise ValueError("상품 이름, 종류, 설명을 모두 적어 주세요.")
    return Product(product_id=f"NEW-{number}", category=category, product_type=kind, product_name=name, company="",
                   risk_grade=None if grade == "없음" else int(grade[0]), principal_protected=protected, description=description)


def _view(session: Session, busy: bool = False) -> list:
    chat = session.chat
    names = {p.product_id: p.product_name for p in chat.products}
    choices = chat.shown if chat.phase == "대화" and not busy else []
    buttons = [gr.update(visible=True, value=f"{n + 1}번 상품으로 할게요") if n < len(choices) else gr.update(visible=False)
               for n in range(MAX_RECOMMENDATIONS)]
    waiting = chat.phase == "직원 확인"
    return [session, talk_html(chat.messages), steps_html(session.steps, names), *buttons,
            gr.update(visible=waiting), gr.update(value="", interactive=not busy), gr.update(interactive=not busy)]


def _say(text: str, session: Session) -> Iterator[list]:
    """모델이 도는 동안 단계가 끝날 때마다 화면을 새로 그린다."""
    text = text.strip()
    if not text:
        yield _view(session)
        return
    session.steps.append(text)
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            session.chat.say(text, on_step=lambda entry: events.put(entry))
        except Exception as error:   # 서버가 꺼져 있어도 화면은 살아 있어야 한다
            print(f"상담 오류: {type(error).__name__}: {error}")
            session.chat.messages.append(Message(role="AI", text=SERVER_DOWN))
        events.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        try:
            entry = events.get(timeout=0.3)
        except queue.Empty:
            yield _view(session, busy=True)
            continue
        if entry is None:
            break
        session.steps.append(entry)
        yield _view(session, busy=True)
    yield _view(session)


def _after(session: Session, act: Callable[[], object]) -> list:
    """고르기와 직원 확인. 새로 생긴 기록을 오른쪽에 더한다."""
    before = len(session.chat.log.entries)
    act()
    session.steps += session.chat.log.entries[before:]
    return _view(session)


CSS = """
:root, .gradio-container { --desk:#e8edf0; --paper:#ffffff; --ink:#1b2a38; --soft:#5b6b79; --line:#c9d3da;
  --pen:#1e4f8f; --red:#c2281f; --ok:#24724f; --serif:"Noto Serif KR","Nanum Myeongjo",AppleMyungjo,Batang,serif;
  --sans:"Pretendard Variable",Pretendard,"Malgun Gothic","Apple SD Gothic Neo",sans-serif; }
.gradio-container { background:var(--desk) !important; color:var(--ink); font-family:var(--sans) !important; max-width:1280px !important; }
#top h1 { font-size:1.5rem; font-weight:700; letter-spacing:-.02em; margin:0; color:var(--ink); }
#top p { margin:.25rem 0 0; color:var(--soft); }
.talk, .steps { background:var(--paper); border:1px solid var(--line); height:62vh; overflow-y:auto; padding:1.25rem; box-sizing:border-box;
  color:var(--ink); font-size:1rem; line-height:1.6; }
.talk { border-radius:14px; } .steps { border-radius:2px; border-top:4px solid var(--red); }
.talk p, .steps p { margin:0; color:inherit; }
.say { max-width:88%; margin:0 0 1rem; } .say .who { display:block; font-size:.8rem; color:var(--soft); margin-bottom:.15rem; }
.say > p { display:inline-block; padding:.55rem .85rem; border-radius:4px 14px 14px 14px; background:#eef3f6; }
.say.customer { margin-left:auto; text-align:right; } .say.customer > p { background:var(--pen); color:#fff; border-radius:14px 4px 14px 14px; text-align:left; }
.say.staff > p { background:#fbeceb; }
.source { font-family:var(--serif); color:#33485a; quotes:none; }
q.source { display:block; margin:.2rem 0 0; padding-left:.7rem; border-left:2px solid var(--line); font-size:.94em; line-height:1.55; }
.card { margin:.7rem 0 0; padding:.9rem 1rem; border:1px solid var(--line); border-radius:4px; background:var(--paper); }
.card h3 { font-size:1.05rem; margin:0; color:var(--ink); line-height:1.4; } .card .grade { color:var(--soft); font-size:.9rem; }
.card ul { margin:.5rem 0 0; padding:0; list-style:none; } .reasons li + li { margin-top:.6rem; }
.needs li { display:inline-block; font-size:.9rem; font-weight:600; margin-right:.8rem; } .met { color:var(--ok); } .unmet { color:var(--red); }
.steps ol { list-style:none; margin:0; padding:0; } .steps .empty { color:var(--soft); }
.steps .round { font-weight:700; margin:1.4rem 0 .6rem; padding-bottom:.35rem; border-bottom:1px solid var(--line); } .steps .round:first-child { margin-top:0; }
.step { margin:0 0 .85rem; } .step h4 { font-size:.85rem; font-weight:600; color:var(--soft); margin:0; }
.step .note { font-size:.85rem; color:var(--soft); }
.checks { list-style:none; margin:.4rem 0 0; padding:0; } .checks li { margin:0 0 .7rem; padding-left:1.4rem; position:relative; }
.checks li::before { position:absolute; left:0; font-weight:700; } .kept::before { content:"✓"; color:var(--ok); } .fixed::before { content:"✎"; color:var(--red); }
.fixed del { color:var(--red); text-decoration:line-through; text-decoration-thickness:2px; } .fixed ins { display:block; text-decoration:none; color:var(--ink); }
.fixed ins.gone { color:var(--soft); } .fixed small { display:block; color:var(--soft); font-size:.85rem; }
.stamp { display:inline-block; margin-top:.3rem; width:4rem; height:4rem; line-height:3.6rem; text-align:center; border:3px solid var(--red); border-radius:50%;
  color:var(--red); font-family:var(--serif); font-weight:700; font-size:1.15rem; transform:rotate(-9deg); }
@media (prefers-reduced-motion:no-preference) { .stamp { animation:press .28s ease-out; } @keyframes press { from { transform:rotate(-9deg) scale(1.7); opacity:0; } } }
button:focus-visible, textarea:focus-visible, input:focus-visible { outline:3px solid var(--pen) !important; outline-offset:2px; }
@media (max-width:768px) { .talk, .steps { height:auto; max-height:none; padding:1rem; } .say { max-width:96%; } }
"""
# 명조는 원문을 가리는 데 쓴다. 인터넷이 없으면 컴퓨터에 있는 명조를 쓴다
HEAD = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+KR:wght@400;700&display=swap">'
# 새 말이 나오면 아래로 내린다
SCROLL = "() => setTimeout(() => document.querySelectorAll('.talk, .steps').forEach(e => { e.scrollTop = e.scrollHeight; }), 60)"


def _models() -> tuple[LLM, LLM, LLM]:
    """조건과 말을 읽는 모델, 상품을 고르는 모델, 스스로 검사하는 모델. 따로 정하지 않으면 같은 모델이다."""
    return OllamaLLM(), OllamaLLM(model=os.environ.get("RECOMMEND_MODEL")), OllamaLLM(model=os.environ.get("JUDGE_MODEL"))


def build_page(make_models: Callable[[], tuple[LLM, LLM, LLM]] = _models) -> gr.Blocks:
    customers = {c.customer_id: c for c in load_customers()}
    labels = [(f"{c.label} ({c.age} {c.job}, {c.risk_type or '진단 전'})", c.customer_id) for c in customers.values()]

    def start(customer_id: str) -> list:
        return _view(Session(Chat(customers[customer_id], load_products(), *make_models())))

    def choose(number: int):
        return lambda session: _after(session, lambda: session.chat.choose(session.chat.shown[number].product_id))

    def add(session: Session, *form):
        try:
            product = make_product(session.added + 1, *form)
        except ValueError as error:
            raise gr.Error(str(error)) from None
        session.chat.add_product(product)
        session.added += 1
        session.steps.append(f"새 상품을 넣음: {product.product_name}")
        return _view(session)

    with gr.Blocks(title="FinSafe Advisor", analytics_enabled=False) as page:
        session = gr.State()
        with gr.Row(elem_id="top"):
            gr.HTML("<h1>FinSafe Advisor</h1><p>AI가 권하고, 자기 말을 다시 검사하고, 직원이 마지막에 확인합니다. 고객과 상품은 모두 가상입니다.</p>")
            customer = gr.Dropdown(labels, value=labels[0][1], label="고객", scale=0, min_width=320)
        with gr.Row(equal_height=False):
            with gr.Column(scale=11, min_width=320):
                talk = gr.HTML(label="대화")
                with gr.Row():
                    choices = [gr.Button(visible=False, size="sm") for _ in range(MAX_RECOMMENDATIONS)]
                with gr.Row():
                    text = gr.Textbox(placeholder="찾는 상품이나 궁금한 점을 적어 주세요", show_label=False, scale=5, autofocus=True)
                    send = gr.Button("보내기", variant="primary", scale=1, min_width=90)
                gr.Examples(EXAMPLES, inputs=text, label="이렇게 말해 보세요")
            with gr.Column(scale=9, min_width=320):
                steps = gr.HTML(label="검사 과정")
                with gr.Group(visible=False) as staff:
                    reason = gr.Textbox(label="직원: 돌려보낼 때 까닭", placeholder="예: 비상금은 남겨 두세요")
                    with gr.Row():
                        back = gr.Button("돌려보내기")
                        approve = gr.Button("확인", variant="primary")
        with gr.Accordion("새 상품 넣기", open=False):
            gr.Markdown("여기에 넣은 상품은 이 대화에서만 쓰여요. AI는 이 설명을 처음 읽고 스스로 판단해요.")
            with gr.Row():
                form = [gr.Textbox("가상 든든 정기예금", label="상품 이름"), gr.Radio(["예금", "증권", "보험"], value="예금", label="구분"),
                        gr.Textbox("정기예금", label="종류"),
                        gr.Dropdown(["없음", *(f"{n}등급" for n in range(1, 7))], value="없음", label="위험등급"),
                        gr.Checkbox(True, label="원금 보장")]
            form.append(gr.Textbox(
                "만기 1년 동안 연 3.0%의 정해진 이자를 주는 정기예금이다. 예금자보호법에 따라 원금과 이자를 합해 1인당 1억 원까지 보호된다. "
                "만기 전에 해지하면 이자가 연 0.5%로 줄어든다. 가입 금액은 10만 원부터다.", label="상품 설명", lines=3))
            put = gr.Button("상품 목록에 넣기")

        view = [session, talk, steps, *choices, staff, text, send]
        page.load(start, customer, view)
        customer.change(start, customer, view)
        for event in (send.click, text.submit):
            event(_say, [text, session], view).then(None, js=SCROLL)
        for number, button in enumerate(choices):
            button.click(choose(number), session, view).then(None, js=SCROLL)
        approve.click(lambda s: _after(s, lambda: s.chat.staff(True)), session, view).then(None, js=SCROLL)
        back.click(lambda s, why: _after(s, lambda: s.chat.staff(False, why.strip())), [session, reason], view).then(None, js=SCROLL)
        put.click(add, [session, *form], view).then(None, js=SCROLL)
    return page


def main() -> None:
    build_page().launch(server_name="127.0.0.1", server_port=int(os.environ.get("UI_PORT", "7860")), share=False,
                        css=CSS, head=HEAD, theme=gr.themes.Base(), footer_links=[])


if __name__ == "__main__":
    main()
