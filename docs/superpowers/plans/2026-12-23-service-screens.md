# 메인 페이지, 로그인, 챗봇 화면 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 메인 페이지 → 로그인 → 투자성향 확인 → 챗봇 → 선택 기록으로 이어지는 화면을 만들고, 지금 있는 추천·스스로 검사 코드에 연결한다.

**Architecture:** 대화 규칙은 `app/chat.py`에 그대로 두고 직원 단계만 뺀다. FastAPI 서버(`app/web.py`)가 로그인과 대화 상태를 들고, 화면은 `app/static/`의 HTML, CSS, JS가 그린다. 답을 기다리는 동안의 단계는 한 줄에 JSON 하나씩 흘려보낸다.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, WebGL2(유리), 화면 라이브러리 없음

**Spec:** `docs/specs/2026-12-23-service-flow.md` (작성자 승인 2026-12-23 "ㅇㅇ 만들어"), 대화 규칙은 `docs/specs/2026-12-23-self-judging-chat-design.md` 5장

## Global Constraints

- 고객과 상품은 가상만 쓴다. 메인 페이지의 예시 대화는 "예시"라고 적는다.
- 추천·판단 지시문(`agents/`)은 바꾸지 않는다. 바꾸면 지금까지 잰 점수와 견줄 수 없다.
- 검사 전 문장은 고객이 보는 대화에 나오지 않는다. "검사 과정 보기"에만 나온다.
- 화면은 서버가 준 글을 글자로만 넣는다(`textContent`). HTML로 넣지 않는다.
- 비밀번호는 `hashlib.scrypt`로 바꾸어 저장한다. 로그인 쿠키는 `HttpOnly`, `SameSite=Lax`다.
- 회원가입, 투자성향 설문, 상품 가입, 상담원 연결은 만들지 않는다.

## Review Focus

- 답을 기다리는 동안 또 보냄 → 두 번 처리하지 않고 409로 막는다 (Task 3)
- 모델 서버가 꺼짐 → 대화가 보내기 전으로 돌아가고 적은 글이 남는다 (Task 1, 4)
- 남의 상담 기록 주소를 넣음 → 없는 것과 똑같이 404 (Task 3)
- 투자성향 확인을 건너뛰고 대화 주소를 부름 → 403 (Task 3)
- 한글을 조합하는 중에 Enter → 보내지 않는다 (Task 4)

---

### Task 1: 대화 규칙에서 직원 빼기

**Files:** Modify `app/chat.py`, `tests/app/test_chat.py`

**Interfaces — Produces:** `Message.role: Literal["고객","AI"]`, `Message.receipt: Card | None`, `Chat.chat_id: str`, `Chat.save() -> Path`(기록 폴더의 `chats/{chat_id}.json`), `load_talks(customer_id) -> list[Talk]`(최근 것부터), `Talk(chat_id, customer_id, created_at, messages)`

- [ ] 실패하는 시험: 고르면 `CHOSEN` 문구와 `receipt`가 나오고 대화가 이어진다. 추천, 답, 선택이 있을 때마다 판단 기록과 대화가 저장된다. 모델이 예외를 내면 `messages, wishes, asked, phase, shown`이 말하기 전과 같다. 다른 고객의 대화는 `load_talks`에 나오지 않는다.
- [ ] `Chat.staff`, `STEP_STAFF`, `WAITING`, `DONE`과 "직원 확인"·"끝" 상태를 지우고 위 시험을 통과시킨다.
- [ ] 커밋

### Task 2: 로그인과 투자성향 확인의 규칙

**Files:** Create `app/accounts.py`, `rules/diagnosis.py`, `fixtures/accounts.json`, `tests/app/test_accounts.py`, `tests/rules/test_diagnosis.py`; Modify `core/models.py`, `core/fixtures.py`, `fixtures/customers.json`

**Interfaces — Produces:** `Customer.diagnosed_on: date | None`, `VALID_MONTHS = 12`, `diagnosis_state(customer, today) -> Literal["있음","없음","기한 지남"]`, `hash_password(password, salt=None) -> str`, `sign_in(login_id, password) -> str | None`(고객 번호)

- [ ] 실패하는 시험: 진단일에서 12개월째 되는 날까지는 "있음", 다음 날은 "기한 지남", 성향이 없으면 "없음". 맞는 비밀번호만 고객 번호를 돌려주고, 없는 아이디와 틀린 비밀번호는 둘 다 `None`이다. `accounts.json`의 비밀번호 칸에는 체험용 비밀번호가 그대로 들어 있지 않다.
- [ ] 가상 고객의 진단일은 "며칠 전"으로 적어 둔다. 날짜로 적으면 1년 뒤에 시연이 멈춘다.
- [ ] 구현하고 커밋

### Task 3: 서버

**Files:** Create `app/steps.py`, `app/web.py`, `tests/app/test_steps.py`, `tests/app/test_web.py`; Delete `app/ui.py`, `tests/app/test_ui.py`; Modify `pyproject.toml`

**Interfaces — Produces:**

| 주소 | 하는 일 | 못 할 때 |
| --- | --- | --- |
| `GET /`, `/login`, `/profile`, `/chat` | 화면. 로그인 전이면 `/login`, 확인 전이면 `/profile`로 보낸다 | |
| `POST /api/login` `{login_id, password}` | 쿠키를 준다 | 401 |
| `POST /api/logout` | 로그인을 지운다 | |
| `GET /api/demo` | 체험용 고객 목록 | |
| `GET /api/me` | 고객, 진단 상태, 권할 수 있는 등급 | 401 |
| `POST /api/profile` `{unchanged}` | 그대로면 대화를 연다 | 진단이 없거나 기한이 지났거나 바뀌었으면 `ok: false`와 안내 |
| `GET /api/chat`, `POST /api/chat/new` | 지금 대화, 새 대화 | 403 |
| `POST /api/chat/say` `{text}` | 한 줄에 JSON 하나: `step`, `done`, `error` | 409, 422 |
| `POST /api/chat/choose` `{product_id}` | 고르기 | 409 |
| `POST /api/chat/product` | 이 대화에만 새 상품 넣기 | 422 |
| `GET /api/talks`, `/api/talks/{chat_id}` | 지난 상담 | 404 |

`step_view(entry, names) -> dict`: `{title, text, note, checks: [{before, after, why, shown}]}`

- [ ] 실패하는 시험(가짜 모델과 `TestClient`): 위 표의 되는 것과 못 할 때, Review Focus의 1·3·4번째
- [ ] `create_app(make_models) -> FastAPI`를 만들고 `python -m app.web`으로 127.0.0.1에만 띄운다
- [ ] 커밋

### Task 4: 챗봇 화면

**Files:** Create `app/static/chat.html`, `chat.js`, `style.css`

- [ ] 설계 그림 2의 자리대로 만든다. 처음 질문 4개는 가상 고객의 `demo_questions`에서 가져오지 않고 화면에 정해 둔다. 추천한 뒤의 질문은 "1번은 손실이 날 수 있어요?"처럼 한 상품을 가리킨다.
- [ ] 가짜 모델로 띄워 1440×900과 390×844에서 캡처해 눈으로 확인한다. 가로로 넘치지 않는다. 한글 조합 중 Enter를 시험한다.
- [ ] 커밋

### Task 5: 메인, 로그인, 투자성향 확인 화면

**Files:** Create `app/static/index.html`, `login.html`, `profile.html`, `glass.js`, `main.js`

- [ ] 메인: 시안의 유리와 네 장면을 스크롤로 넘기는 예시 대화로 쓴다. 움직임을 줄이라는 설정이면 멈춘 유리를 쓴다. WebGL2가 없으면 유리 없이도 글이 다 읽힌다.
- [ ] 두 크기에서 캡처해 확인하고 커밋

### Task 6: 실제 AI로 대화 열 개

- [ ] 학원 서버의 모델로 설계 6장의 대화를 화면에서 직접 해 본다. 답하는 데 걸린 시간을 잰다. 결과와 실패를 `docs/process/`에 적는다.

### Task 7: 마무리

- [ ] `python -m pytest -q -W error` 전체 통과, 다른 에이전트의 검토, 체크리스트와 설계 문서 고치기
