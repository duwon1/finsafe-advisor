# 추천한 뒤의 상담 구현 계획

| 버전 | 날짜 | 상태 | 바뀐 점 |
| --- | --- | --- | --- |
| v1.0 | 2026-12-25 | 사용 중 | 첫 판. 만들면서 달라진 것은 설계 문서 13장에 있다 |

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 추천한 상품을 견주어 보여 주고, 앞 대화를 이어 상품 정보 안에서만 답하고, 정하기 전에 이해를 확인하고, 상담을 요약한다. 같은 계정을 쓰는 다른 사람에게 앞사람의 상담이 보이는 문제도 고친다.

**Architecture:** 고르기(`agents/picker.py`)와 설명하기(`agents/explain.py`, `agents/understanding.py`)를 따로 두고 `app/chat.py`가 잇는다. AI가 쓴 문장은 근거 구절이 상품 정보나 낱말 풀이에 글자 그대로 있을 때만 화면에 나간다. 이유를 쓰고 스스로 검사하던 길(`agents/recommender.py`, `self_check.py`, `answer.py`)은 채점 코드가 쓰고, 90문제를 통과할 때까지 되돌아갈 자리이므로 그대로 둔다.

**Tech Stack:** Python, FastAPI, LangGraph, Ollama, pydantic, 라이브러리 없는 JS와 CSS

**Spec:** `docs/specs/2026-12-24-after-recommendation-design.md` (v1.0)

**이번에 하지 않는 것:** 설계 9장의 90문제와 연습 질문, 실제 모델로 재기, `eval/service.py` 고치기, 배포(버셀, 이용 횟수 제한).

## Global Constraints

- 작업 자리는 `E:/finsafe-watch`, 브랜치 `feat/watch-main`. `E:/finsafe-advisor-fix`는 고치지 않는다. 올리기(push), 합치기, 배포는 하지 않는다.
- Python은 `/e/finsafe-advisor-fix/.venv/Scripts/python.exe`, 환경 변수 `PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1`.
- 낱말로 뜻을 가리는 규칙은 만들지 않는다. 코드는 값이 정해진 것만 본다.
- 상품 정보에 없는 숫자나 한자가 든 문장, 근거를 찾지 못한 문장은 빼고 보여 준다. 남은 문장이 없으면 "지금은 확인하지 못했어요".
- 투자성향 확인, 되묻기, 등급 거르기, 검색, `TURN_SYSTEM_PROMPT`, `EXTRACT_SYSTEM_PROMPT`, `CAUTION_SYSTEM_PROMPT`는 바꾸지 않는다. 바꾸면 다시 재야 한다.
- 고객 화면에 "가상", "체험", "수업"이 나오지 않는다.
- 고객이 읽는 말은 쉬운 해요체. 보증하는 말("검증 완료")은 쓰지 않는다.

## Review Focus

1. 모델이 꺼진 채 "이 상품으로 할게요"를 누름 → 대화가 누르기 전으로 돌아가고 다시 누를 수 있다 (Task 6, 7)
2. 이해 확인 중에 다른 것을 묻거나 다른 상품으로 바꾸거나 다시 찾아 달라고 함 → 틀린 것으로 세지 않고 그 말을 들어준다 (Task 6)
3. 상품 글에 "손실이 날 수 있다"만 있고 언제인지는 없음 → 억지로 지어내지 않고 원금 보장을 묻는다 (Task 5)
4. 고른 모델이 없는 번호나 같은 번호를 두 번 답함 → 있는 상품만 한 번씩 보여 준다 (Task 3)
5. "1번이 2번보다 안전해요"처럼 상품 번호를 숫자로 착각해 맞는 문장을 뺌 → 번호는 숫자로 세지 않는다 (Task 4)

---

### Task 1: 앞사람의 상담이 보이지 않게 하기

**Files:** Modify `app/chat.py`(Talk, load_talks, Chat), `app/web.py`(Session, login, talks). Test `tests/app/test_web.py`, `tests/app/test_chat.py`

**Interfaces:** Produces `Chat(..., visitor: str = "")`, `Talk.visitor: str = ""`, `load_talks(customer_id: str, visitor: str) -> list[Talk]`(visitor가 빈 글이면 빈 목록), `web.VISITOR = "finsafe_visitor"`

방법: 계정 네 개를 모두가 함께 쓰므로 계정만으로는 사람을 가를 수 없다. 로그인할 때 브라우저마다 추측할 수 없는 값(`secrets.token_urlsafe(32)`)을 쿠키로 주고(HttpOnly, SameSite=Lax, 30일), 계정과 이 값이 모두 같은 상담만 보여 준다. 값이 없는 옛 기록은 아무에게도 보이지 않는다.

- [ ] 실패하는 테스트를 쓴다: 두 브라우저(TestClient 둘, 같은 앱)가 같은 계정 A로 들어온다. 첫 브라우저의 상담이 둘째의 `/api/talks`에 없고 `/api/talks/{id}`는 404. 첫 브라우저는 로그아웃했다 다시 들어와도 자기 상담이 보인다. visitor 없이 저장된 옛 기록은 보이지 않는다
- [ ] 돌려서 실패를 확인하고, 만들고, `pytest tests/app -q` 통과를 확인한다
- [ ] 커밋

### Task 2: 근거 원문을 문장 처음부터 보여 주기

**Files:** Modify `rules/fact_check.py`(quote_to_show). Test `tests/rules/test_fact_check.py`

**Interfaces:** `quote_to_show(quote, description, short=False) -> str | None`의 모양은 그대로다. 돌려주는 글이 구절의 앞 문장 끝 다음부터 마침표까지가 된다. `MAX_HEAD = 200`자 안에 앞 문장의 끝이 없으면(표나 목록) 지금처럼 구절부터 보여 준다.

- [ ] 테스트: `quote_to_show("손실이 발생할 수 있다", F-002의 설명)`은 `"원금이 보장되지 않으며, 금리가 오르면 채권 가격이 내려 손실이 발생할 수 있다."`. `"0.22%이며 환매수수료는 없다"`는 `"총보수는 연 0.22%이며 환매수수료는 없다."`(소수점은 문장의 끝이 아니다). 첫 문장의 구절은 글의 처음부터. 앞에 마침표 없이 200자가 넘으면 구절부터
- [ ] 실패 확인, 만들기, 전체 테스트. 구절부터 시작하는 것을 정답으로 적어 둔 테스트는 새 뜻에 맞게 고친다
- [ ] 커밋

### Task 3: 번호로 고르기

**Files:** Create `agents/product_info.py`, `agents/picker.py`. Modify `agents/self_check.py`, `agents/needs.py`, `agents/flow.py`, `core/models.py`, `finetune/pick.py`. Test `tests/agents/test_picker.py`, `test_needs.py`, `test_flow_pick.py`

**Interfaces (Produces):**
- `agents.product_info.product_card(product) -> str`, `source_of(quote: str, product: Product) -> str | None` (`self_check`에서 옮기고 거기서는 불러 쓴다)
- `agents.picker.PICK_SYSTEM_PROMPT`, `PickOutput`, `PICK_LIMIT = 300`, `pick_prompt(question, risk_type, products, limit=PICK_LIMIT) -> str`, `pick(customer, question, products, llm) -> list[str]`(상품 번호. 없는 번호와 겹친 번호는 뺀다. 고른 것이 모두 없는 번호면 `LLMOutputError`). `finetune/pick.py`의 글은 이 함수로 만든다. 학습할 때와 쓸 때의 글이 같아야 한다
- `agents.needs.check_needs(product, needs, llm) -> list[NeedCheck]`: 상품 정보만 보고 답한다. 근거를 찾지 못한 "맞음"은 "정보에 없음"
- `consult(..., pick_only: bool = False)`: True면 이유를 쓰지 않고 `ConsultResult.picked: list[str]`에 상품 번호를 담는다. 꼭 원하는 것이 있을 때만 `judge_llm`으로 상품마다 맞는지 본다. False면 지금과 똑같다

- [ ] 테스트: `finetune.pick.pick_prompt`의 글이 옮기기 전과 글자까지 같다(옮기기 전 글을 테스트에 적어 둔다). `pick`이 `[2, 2, 99]`에서 둘째 상품만 돌려주고 `[99]`는 오류, `[]`는 빈 목록. `pick_only`에서 추천 상태와 `picked`, 단계 이름(위험 성향 확인 → 조건 추출 → 적합성 검사 → 추천 선택 → 꼭 원하는 것), 원하는 것이 없으면 상품마다 부르지 않음, 고른 것이 없으면 "추천 없음"
- [ ] 실패 확인, 만들기, 전체 테스트(기존 `test_flow*`, `test_pick`, `test_service`가 그대로 통과)
- [ ] 커밋

### Task 4: 낱말 풀이와 설명하는 AI

**Files:** Create `fixtures/terms.json`, `agents/explain.py`. Modify `core/models.py`(Term), `core/fixtures.py`(load_terms), `fixtures/README.md`. Test `tests/agents/test_explain.py`, `tests/core/test_fixtures.py`

**Interfaces (Produces):**
- `Term(word, meaning, source: Literal["우체국 금융용어사전", "우체국 금융용어사전, 직접 고침", "직접 씀"])`, `load_terms() -> list[Term]`
- `Source(label: str, text: str)`, `Line(text: str, source: Source)`
- `terms_in(products, terms) -> list[Term]`: 상품 글에 낱말이 글자 그대로(띄어쓰기 무시) 있는 것만
- `compare(products, llm) -> dict[str, list[Line]]`: 상품마다 무엇에 투자하는지, 언제 손해를 볼 수 있는지. 칸을 나눠 묻는다(`invests`, `loses`). 답을 못 읽으면 빈 목록
- `answer(question, products, order: str, talk: list[tuple[str, str]], terms, llm) -> Answer`, `Answer(where, lines: list[Line], dropped: int)`. where는 "상품 정보", "낱말 풀이", "추천한 까닭", "없음", "답할 수 없음", "어느 상품인지 모름", "못 읽음". `order`는 코드가 견준 위험등급 문장. 대화는 뒤에서부터 3,000자까지만 넣는다(문맥 16,384토큰을 넘지 않게)

문장 확인(`_grounded`): 근거 구절이 그 번호 상품의 설명이나 칸, 또는 붙여 준 낱말 풀이에 있어야 한다. 글의 숫자는 그 상품 정보, 보여 준 상품들의 위험등급, 인용한 구절에 있어야 한다. "1번"부터 "4번"까지의 상품 번호는 숫자로 세지 않는다.

"어느 상품인지 모름"은 설계의 다섯 가지에 하나를 더한 것이다. 되묻는 일은 정말 알 수 없을 때만이라고 설계 3장이 정했고, 그 판단은 뜻을 읽는 AI의 일이다.

낱말 풀이 고르기: 실제 상품 8,000개의 글에서 사전 낱말이 나온 상품 수만 센다(글은 보지 않는다). 많이 나온 차례로 풀이를 하나씩 읽고, 고객이 쉽게 아는 말은 빼고 100개 안팎을 담는다. 설계가 정한 여섯 낱말은 직접 쓴다.

- [ ] 테스트: 근거 있는 문장만 남는다, 없는 숫자와 한자가 든 문장은 빠지고 `dropped`에 센다, "1번이 2번보다 위험등급이 높아요"는 남는다, 낱말 풀이를 근거로 댄 문장의 `label`이 `"낱말 풀이: 듀레이션 (우체국 금융용어사전)"` 모양이다, 설명 글을 읽지 못하면 "못 읽음", 지시문에 상품 글 전체와 대화와 풀이가 들어간다, 대화가 길면 오래된 말부터 빠진다. `load_terms`는 낱말이 겹치지 않고 80~120개, 여섯 낱말이 모두 있다
- [ ] 실패 확인, 만들기, 통과 확인
- [ ] 커밋

### Task 5: 이해 확인 질문

**Files:** Create `agents/understanding.py`, `app/quiz.py`. Modify `agents/caution.py`. Test `tests/agents/test_understanding.py`, `tests/app/test_quiz.py`, `tests/agents/test_caution.py`

**Interfaces (Produces):**
- `agents.caution.find_cautions(product, llm) -> Cautions`, `Cautions(lines: list[str], loss: str | None)`. `pick_cautions`를 대신한다
- `agents.understanding.loss_moment(loss: str, llm) -> str | None`: 손해 문장을 "금리가 오를 때"처럼 "때"로 끝나는 짧은 말로 줄인다. 언제인지 적혀 있지 않거나, 원문에 없는 숫자나 한자가 있거나, "때"로 끝나지 않거나, 40자를 넘으면 None
- `agents.understanding.read_choice(text, question, options, llm) -> int | None`: 고객의 말이 몇 번째 보기인지. 어느 것도 아니면 None
- `app.quiz.Quiz(product_id, question, options, answer, lesson, source: Source, tries=0)`, `make_quiz(product, loss: str | None, llm, shuffle=random.shuffle) -> Quiz`

- 손해 조건을 물을 때: 질문 "이 상품은 어떤 때 손해를 볼 수 있을까요?", 보기 손해 조건, "손해 볼 일이 없어요", "잘 모르겠어요". lesson은 f"{moment} 손해를 볼 수 있어요."
- 손해 조건이 없을 때: 질문 "이 상품은 원금이 보장될까요?", 보기 "네, 보장돼요", "아니요, 원금을 잃을 수 있어요", "잘 모르겠어요". lesson은 "이 상품은 원금이 보장되지 않아요. 넣은 돈보다 적게 돌려받을 수 있어요.", 근거는 상품 정보의 원금 보장 칸
- 섞는 것은 앞의 두 보기다. "잘 모르겠어요"는 늘 맨 뒤에 둔다. 답을 짐작하게 하지 않으면서 찾기 쉽다

- [ ] 테스트: 위 값들, `loss`가 None이면 모델을 부르지 않음, 섞어도 `answer`가 보기 안에 있음, `loss_moment`가 None이 되는 네 경우
- [ ] 실패 확인, 만들기, 통과 확인, 커밋

### Task 6: 대화에 잇기

**Files:** Create `app/cards.py`. Modify `app/chat.py`, `app/steps.py`, `app/web.py`. Test `tests/app/test_cards.py`, `test_chat.py`, `test_steps.py`, `test_web.py`

**Interfaces (Produces, 화면이 받는 것):**
- `Card(product_id, name, grade, lines: list[Line], fits: list[str], needs, cautions)`
- `Summary(product_id, name, grade, cautions, understood: "확인함" | "확인 못 함" | None, to_ask: list[str])`
- `Message(role, text, sources: list[Source], cards, options: list[str], summary: Summary | None)`. `quote`와 `receipt`는 없앤다
- `app.cards.risk_order(products) -> str`: 하나면 "", 등급이 모두 같으면 "위험등급은 같아요.", 둘이면 "1번이 2번보다 더 위험해요.", 셋 이상이면 "1번이 가장 위험해요."(맨 위 등급이 여럿이면 "1번과 2번이 가장 위험해요."). 등급이 없는 상품은 견주지 않는다
- `app.cards.fit_points(product, conditions, risk_type) -> list[str]`: 투자성향에 맞는 등급, 말한 상품 종류, 말한 위험 선호(`search.shortlist`의 규칙)
- `Models`는 넷이 된다: 말을 읽는 모델, 고르는 모델(`RECOMMEND_MODEL`), 주의할 점과 꼭 원하는 것을 보는 모델(`JUDGE_MODEL`), 설명하는 모델(`EXPLAIN_MODEL`). `Chat(customer, products, llm, recommend_llm, judge_llm, explain_llm, retriever=None, visitor="")`

**규칙:**
- 카드 차례: 꼭 원하는 것을 못 채우는 수가 적은 것부터, 같으면 위험한 것부터. 원하는 것을 말하지 않았으면 설계대로 위험한 것부터가 된다
- 추천 글: "두 상품을 찾았어요. 1번이 2번보다 더 위험해요. 어느 쪽이 궁금하세요?" 하나면 "상품 하나를 찾았어요. 궁금한 점을 편하게 물어보세요."
- 견주는 문장이 하나도 남지 않은 카드에는 상품 정보의 종류 칸으로 "채권형 상품이에요."를 넣는다
- 답: "없음"이면 "상품 정보에 없어요. 판매사에 물어보실 것에 적어 둘게요."라고 하고 고객의 말을 그대로 `to_ask`에 담는다(같은 말은 한 번). "답할 수 없음"이면 "그건 제가 답할 수 없어요. 상품 정보에 있는 것만 말씀드려요." "추천한 까닭"이면 상품마다 맞는 점과 "조건에 맞는 후보 가운데 AI가 골랐어요. 고른 까닭을 따로 적지는 않아요." `to_ask`는 새로 추천하면 비운다
- 고르면: 원금 보장 상품은 바로 요약. 아니면 이해 확인. 맞으면 "맞아요. {lesson}"과 원문, 요약. 처음 틀리거나 모르면 lesson과 원문을 보여 주고 한 번 더. 두 번째도 아니면 막지 않고 요약에 "확인 못 함"
- 이해 확인 중에 보기가 아닌 말: 상품을 물으면 답하고 다시 묻는다, 다른 상품을 고르면 그 상품으로 다시 시작한다, 새로 바라는 것을 말하면 이해 확인을 그만두고 다시 찾는다, 싫다고 하면 그만둔다, 그 밖에는 보기를 다시 보여 준다. 어느 것도 틀린 것으로 세지 않는다
- 요약 글: "상담 내용을 정리했어요. 가입은 하지 않았어요."
- `choose`도 `say`처럼 실패하면 하기 전으로 돌아간다. 서버는 503과 `SERVER_DOWN`
- 단계 이름: "상품 견주기", "질문에 답하기", "이해 확인". 뺀 문장이 있으면 note에 "근거를 찾지 못한 문장 N개는 뺐어요."

- [ ] 테스트: 설계 3장의 대화를 처음부터 끝까지 가짜 모델로 돌린다. 위 규칙마다 하나씩. Review Focus 1, 2. 이유를 보던 기존 테스트는 새 카드의 뜻으로 고치고, 되묻기, 보험, 검색, 저장, 되돌리기 테스트는 뜻을 바꾸지 않는다
- [ ] 실패 확인, 만들기, 전체 테스트, 커밋

### Task 7: 상담 화면

**Files:** Modify `app/static/chat.js`, `live.js`(DOING 표만), `chat.css`

- 카드: 이름, 등급 눈금, 견주는 말(근거는 누르면 펼침), 맞는 점, 꼭 원하는 것, "꼭 알아 두세요", 고르기 버튼
- 답 아래에 근거 원문을 이름표와 함께. 이해 확인은 말풍선 안의 버튼 셋, 답하면 잠기고 고른 것이 표시된다. 지난 상담에서는 처음부터 잠겨 있다
- 요약: 고른 상품과 등급, 꼭 알아 두실 점, 이해 확인 결과, 판매사에 물어볼 것(없으면 칸을 만들지 않음), "더 물어보기"와 "새 상담"
- 고르기를 누르면 AI를 부르므로 기다리는 말풍선을 보여 준다
- AI가 고친 문장을 보여 주던 코드(live.js의 `check`, `correct`)는 90문제를 통과할 때까지 남긴다. 고친 문장이 없으면 나오지 않는다

- [ ] 연습 모델 서버로 띄워 컴퓨터(1440)와 휴대폰(390) 크기에서 처음부터 요약까지 눌러 본다: 콘솔 오류 0, 가로 넘침 0, 이해 확인을 틀린 길과 맞은 길, 모델이 꺼진 길(Review Focus 1), 지난 상담 다시 보기
- [ ] 전체 테스트, 커밋

### Task 8: 메인 화면의 말과 문서

**Files:** Modify `app/static/index.html`, `docs/decisions.md`(1-13 고침, 4-14 앞사람 상담, 4-15 올리는 방법은 "정함, 아직 올리지 않음"), `docs/specs/2026-12-23-service-flow.md`, `docs/specs/2026-12-24-after-recommendation-design.md`(v1.1: 더하거나 바꾼 것), `docs/mini-project-checklist.md`, `README.md`/`docs/README.md`(모델 넷의 환경 변수). Test `tests/app/test_web.py`

- 메인에서 "자기 말을 다시 확인한다"는 말을 모두 뺀다. 새 이야기: 손해 볼 수 있는 경우부터 말한다, 없는 것은 없다고 한다, 정하기 전에 이해를 확인한다
- [ ] 테스트: 메인 글에 "한 번 더 확인하는", "다시 읽고", "고쳤는지"가 없다
- [ ] 두 크기로 다섯 장면을 찍어 글이 시계와 겹치지 않는지 본다
- [ ] 전체 테스트, 커밋, 브랜치 전체를 독립 검토
