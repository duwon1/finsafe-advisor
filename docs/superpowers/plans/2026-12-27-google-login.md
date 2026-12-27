# 구글 로그인과 상담 저장 구현 계획

| 버전 | 날짜 | 상태 | 바뀐 점 |
| --- | --- | --- | --- |
| v1.1 | 2026-12-27 | 사용 중 | 다 끝남. 로그인은 PKCE 대신 ID 토큰 방식으로 바꿔 만들었다(설계 5장) |
| v1.0 | 2026-12-27 | 사용 중 | 첫 판 |

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 구글로 로그인한 회원이 투자성향을 고르고, 상담이 Supabase에 저장되어 어느 기기에서나 다시 볼 수 있다.

**Architecture:** 서버가 요청마다 상담 상태를 불러와 이어 가고 다시 저장한다(기억을 갖지 않는다). 로그인하는 문(`app/door.py`)과 상담 보관함(`app/talks.py`)을 갈아 끼운다: 설정이 있으면 Supabase, 없으면 전부터 쓰던 비밀번호와 파일. Supabase는 라이브러리 없이 REST로 부른다(`app/supabase.py`, httpx).

**Tech Stack:** FastAPI, httpx, pydantic, Supabase Auth(ID 토큰)와 PostgREST, PostgreSQL RLS, 라이브러리 없는 JS

**Spec:** `docs/specs/2026-12-27-members-and-hosting-design.md` 3장의 1차례

## Global Constraints

- 작업 자리 `E:/finsafe-watch`, 브랜치 `feat/watch-main`. 올리기, 합치기, 배포는 하지 않는다. 키와 비밀번호는 읽지도 적지도 않는다.
- 설정 이름: `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SITE_URL`(기본 `http://localhost:7860`). 관리자 열쇠(`sb_secret_`)는 쓰지 않는다.
- 열쇠 쿠키는 HttpOnly, SameSite=Lax, `SITE_URL`이 https면 Secure.
- 화면에는 "가상", "체험", "수업"이 나오지 않는다. 쉬운 해요체.
- 기존 아이디와 비밀번호 로그인의 동작과 테스트는 그대로 통과한다.

## Review Focus

1. 회원 A의 상담 번호를 회원 B가 주소나 쿠키에 넣음 → 보이지도, 이어지지도, 덮어써지지도 않는다 (Task 1, 3, 4)
2. 답을 만드는 중에 같은 상담을 다른 탭에서 또 말함 → 하나만 처리하고, 끝나면 풀린다 (Task 2, 4)
3. 접근 토큰이 끝난 뒤 말함 → 로그아웃되지 않고 새 토큰으로 이어진다. 스트리밍 답에도 새 쿠키가 실린다 (Task 3, 4)
4. Supabase가 잠깐 안 됨 → 로그인 화면으로 쫓아내지 않고 다시 시도하라고 한다 (Task 3, 4)
5. 남이 만든 로그인 주소(코드)를 누름 → 들어가지지 않는다 (Task 3, 4)

---

### Task 1: 데이터베이스와 "내 줄만" 규칙

**Files:** Create `supabase/schema.sql`, `tests/supabase/rls.mjs`(PGlite로 돌리는 시험), `docs/supabase-setup.md`

**Interfaces (Produces):** 표 `profiles(user_id, risk_type, diagnosed_on)`, `talks(chat_id uuid, user_id, created_at, title, state jsonb, busy_until)`. 함수 `delete_me()`. `user_id`의 기본값은 `auth.uid()`

- [x] 시험을 먼저 쓴다: 두 회원과 로그인하지 않은 사람으로 읽기, 넣기, 고치기, 지우기. 남의 줄은 읽기 0건, 고치기와 지우기 0건, 남의 이름으로 넣기는 오류. 있는 남의 `chat_id`로 넣기는 오류이고 내용이 드러나지 않는다. `delete_me()`는 부른 사람만 지우고 두 표도 비운다. 다른 회원은 그대로다. 로그인하지 않은 사람은 아무것도 못 한다
- [x] 규칙이 없는 표로 돌려 실패를 확인하고, 규칙을 쓰고, 통과를 확인하고, 커밋

### Task 2: 상담을 꺼내고 넣기

**Files:** Create `app/talks.py`. Modify `app/chat.py`, `app/decision_log.py`. Test `tests/app/test_talks.py`, `tests/app/test_chat.py`

**Interfaces (Produces):**
- `TalkState(BaseModel)`: `chat_id, created_at, messages, phase, wishes, asked, shown, offered, cautions, quiz, to_ask, summary, result, log, added: list[Product], steps: dict[int, list[dict]], pending: str | None`. 속성 `title: str | None`(고객의 첫말)
- `Head(chat_id, created_at, title)`, `Talks` 프로토콜: `get(chat_id) -> TalkState | None`, `past(besides) -> list[Head]`(고객이 말한 상담만, 최근 것부터), `is_busy(chat_id) -> bool`, `take_turn(state) -> bool`, `save(state) -> None`(차례도 돌려준다), `give_back(state) -> None`(하기 전 상태로 되돌리고 차례를 돌려준다)
- `FileTalks(customer_id, visitor)`: 전부터 쓰던 `logs/chats` 폴더
- `Chat.state() -> TalkState`, `Chat.resume(state) -> None`. `Chat`은 파일을 쓰지 않는다. 판단 기록 파일은 `FileTalks`가 쓴다

- [x] 테스트: 되묻는 중, 보여 줄지 묻는 중, 이해 확인 중, 요약 뒤, 새 상품을 넣은 뒤의 다섯 상태에서 `resume(state)`한 대화가 원래 대화와 똑같이 이어진다(JSON으로 바꿨다 돌려도). `take_turn`은 두 번째에 False, `save`나 `give_back` 뒤에는 True, 시간이 지나면 True. 다른 사람의 상담은 `get`이 None이고 `take_turn`이 False
- [x] 실패 확인, 만들기, 통과, 커밋

### Task 3: Supabase와 이야기하기

**Files:** Create `app/supabase.py`, `app/door.py`. Modify `app/talks.py`(SupabaseTalks), `pyproject.toml`(web에 httpx). Test `tests/app/test_supabase.py`, `tests/app/test_door.py`

**Interfaces (Produces):**
- `Supabase(url, key, http=None)`: `authorize_url(challenge, redirect_to) -> str`, `exchange(code, verifier) -> Tokens`, `refresh(token) -> Tokens`, `sign_out(access)`, `rows(access, table, params) -> list[dict]`, `insert`, `update(...) -> list[dict]`, `call(access, function)`. 오류 `SignedOut`(401), `Unreachable`(연결 실패와 5xx), `Conflict`(409)
- `Person(customer: Customer, talks: Talks)`
- `Door` 프로토콜: `kind: "google" | "password"`, `who(request) -> Person | None`, `leave(request, response)`, `set_risk(request, risk_type)`. `PasswordDoor`, `GoogleDoor`

- [x] 테스트(httpx.MockTransport로 요청의 주소, 머리, 본문까지 본다): 로그인 주소의 칸, 코드 바꾸기, 끝나 가는 토큰을 새로 받음, 새로 받지 못하면 None, 5xx는 `Unreachable`이고 None이 아님, 모든 표 요청에 회원의 토큰이 실림, `take_turn`의 조건 있는 고치기와 넣기
- [x] 실패 확인, 만들기, 통과, 커밋

### Task 4: 서버를 갈아 끼우기

**Files:** Modify `app/web.py`. Test `tests/app/test_web.py`, `tests/app/test_web_google.py`(기억을 가진 가짜 Supabase로 처음부터 끝까지)

**Interfaces (Produces):** `create_app(make_models, catalog, door)`. 새 주소: `GET /auth/google`, `GET /auth/callback`, `POST /api/risk {risk_type}`, `POST /api/leave`(탈퇴), `GET /privacy`. 상담 번호는 쿠키 `finsafe_chat`

- [x] 테스트: 구글로 들어와 성향을 고르고 추천받고 이해 확인과 요약까지. 서버를 새로 만들어도(기억이 사라져도) 같은 쿠키로 이어진다. Review Focus 1~5. 로그아웃하면 쿠키가 모두 지워진다. 탈퇴하면 상담과 성향이 없고 다시 들어오면 새 회원이다. 비밀번호로 켜면 `/auth/google`은 404, 구글로 켜면 `/api/login`과 `/api/demo`는 404
- [x] 실패 확인, 만들기, 전체 테스트, 커밋

### Task 5: 화면

**Files:** Create `app/static/signin.html`, `app/static/privacy.html`. Modify `profile.html`, `chat.html`, `chat.js`, `index.html`, `style.css`

- 로그인: 한 문장 안내, "Google로 계속하기" 단추(구글의 공식 로고와 문구), 개인정보 안내 링크
- 투자성향: 처음이면 고르기, 있으면 확인. "바뀐 게 있어요"는 고르기로 이어진다
- 메뉴: 투자성향 바꾸기, 개인정보 안내, 탈퇴하기(한 번 더 묻는다), 로그아웃
- [x] 가짜 Supabase로 켜고 1440과 390에서 처음부터 끝까지, 오류 0, 넘침 0
- [x] 문서(결정 4-4, 4-15, 4-16, 서비스 흐름, 체크리스트, 목록), 전체 테스트, 커밋, 독립 검토
