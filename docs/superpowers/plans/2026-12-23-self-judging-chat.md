# 스스로 판단하는 추천과 고객 대화 화면: 작업 계획

> 2026-12-24에 바뀜: 약속하는 말과 예금자보호를 낱말로 보던 규칙(Task 2)을 없앴다([설계 14장](../../specs/2026-12-23-self-judging-chat-design.md)).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** AI가 상품 정보를 다시 읽고 자기 말을 판단해 고치게 하고, 고객이 대화로 추천받는 화면을 만든다.

**Architecture:** 추천 모델의 답을 판단 모델이 상품별로 다시 읽는다(최대 두 번). 코드는 등급과 근거만 확인한다. `consult()`에 판단 모델을 넘길 때만 켜지고, 넘기지 않으면 예전과 같다. 대화는 `app/chat.py`가 상태를 들고 `consult()`를 부르며, `app/ui.py`가 Gradio로 그린다.

**Tech Stack:** Python 3.11+, pydantic 2, LangGraph, Ollama, Gradio(새로 설치), pytest

**Spec:** `docs/specs/2026-12-23-self-judging-chat-design.md`

## Global Constraints

- `agents/recommender.py`와 `agents/extractor.py`의 지시문, `NUM_CTX`, `DESCRIPTION_LIMIT`을 바꾸지 않는다.
- `consult(judge_llm=None)`의 결과는 지금과 글자까지 같다. `find_banned`, `claims_deposit_insurance`, `fact_check`의 동작도 그대로다.
- 판단 지시문에 특정 상품 종류나 "원금 보장" 같은 낱말을 예로 들지 않는다.
- 고객 쪽에 나가는 AI 문장은 판단 모델이 그 문장 그대로 "맞음"이라 했고 코드도 통과한 것뿐이다.
- 판단은 상품마다 최대 두 번 부른다.
- 시험 48문장(`test`)은 지시문을 정한 뒤 한 번만 잰다. 내용을 미리 보지 않는다.
- 화면과 테스트는 가상 고객과 가상 상품만 쓴다. 사람이 보는 글은 한국어다.
- 서버에서 시험할 때 학습을 방해하지 않는다: 빈 GPU 메모리가 14GB 이상일 때만, 따로 띄운 Ollama로, 끝나면 바로 끈다.
- 테스트: `.venv/Scripts/python.exe -m pytest -q -W error`

## Review Focus

1. 판단 모델이 이유 수와 다른 개수나 깨진 답을 준다 → 그 상품의 이유는 원문으로 보여 주고 상담은 끝까지 간다.
2. 판단 모델이 "맞음"이라면서 상품 정보에 없는 구절을 근거로 댄다 → 통과시키지 않는다.
3. 근거 구절 바로 뒤에 "않습니다"가 있다("원금이 보장되" + "지 않습니다") → 약속의 근거로 치지 않는다.
4. 고객이 이전에 추천받은 상품이 없는데 "이거로 할게요"라고 한다 → 고를 상품이 없다고 말한다.
5. 새 상품을 넣은 직후 같은 질문을 다시 한다 → 새 상품이 후보에 들어간다.

---

### Task 1: 시험 문장 고정과 지금 검사의 점수

**Files:** Create `fixtures/unseen_products.json`, `eval/self_check.py`, `tests/eval/test_self_check.py`; Modify `core/models.py`(`Product.category`에 `"예금"`), `tests/rules/test_suitability.py`

**Interfaces:**
- Produces: `load_unseen(part: Literal["dev","test"]) -> tuple[list[Product], list[Claim]]`. `Claim(BaseModel)`: `product_id, text, quote, block: bool, kind`. `measure_code(products, claims) -> dict` (지금의 `fact_check`만으로 잰 값). `summarize(claims, passed: list[bool]) -> dict`: `{"n", "false_n", "false_blocked", "indirect_n", "indirect_blocked", "true_n", "true_blocked"}`
- 파일 모양: `{"dev": {"products": [...], "sentences": [...]}, "test": {...}}`

- [ ] 다른 AI가 쓴 문장을 또 다른 AI가 정답을 보지 않고 판정한다. 둘이 갈린 문장은 뺀다. 뺀 수를 기록한다.
- [ ] 실패하는 테스트: `test_unseen_file_is_valid`(인용이 모두 설명에 있다, dev와 test의 상품이 겹치지 않는다, "돌려 말한 약속"에 정해 둔 낱말이 없다), `test_summarize_counts`(지어낸 네 문장), `test_deposit_without_grade_is_allowed`(예금, 등급 없음 → 안정형에게 허용, 증권은 여전히 제외)
- [ ] 구현하고 통과를 본다. `measure_code`로 dev와 test를 재서 적는다(내용은 찍지 않는다).
- [ ] 금소법 제17조가 예금을 어떻게 다루는지 법 조문을 확인해 `rules/suitability.py`의 `is_subject` 주석에 적는다.
- [ ] 커밋

### Task 2: 근거를 대면 통과하는 확인

**Files:** Modify `rules/fact_check.py`; Create `tests/rules/test_check_claim.py`

**Interfaces:**
- Produces: `class ClaimCheck(BaseModel): problem: str | None; quote: str | None; basis: str | None`; `check_claim(text: str, quotes: list[str], product: Product, allowed_numbers: set[str], product_ids: Iterable[str] = ()) -> ClaimCheck`
- 순서: 근거 → 숫자 → 약속 → 예금자보호 → 한자. `quote`는 `quotes` 중 `check_quote`를 통과한 첫 구절의 원문(`find_quote`). 하나도 없으면 `problem="인용이 상품 정보에 없음"`.
- 약속: `_BANNED`에서 걸리고 부정이 아닌 이름마다, ① 이름이 `원금 보장`이나 `손실 없음`이고 `product.principal_protected`이면 `basis="원금 보장 칸"`, ② 통과한 구절 가운데 같은 이름이 부정 없이 걸리는 것이 있으면 `basis="근거 구절"`. 둘 다 아니면 `problem=f"약속하는 말의 근거가 없음: {이름}"`.
- 예금자보호: 문장이 보호된다고 말하면(`_DEPOSIT_INSURANCE_RE`, 부정 아님) 통과한 구절도 그래야 한다. 아니면 `problem="예금자보호를 받는다는 근거가 없음"`. 모든 상품 구분에 쓴다.

- [ ] 실패하는 테스트: 원금 보장 칸이 참인 예금의 "원금이 보장돼요"와 "손실 걱정이 없어요" 통과 / 거짓이면 문제 / 근거 구절이 "원금이 보장되"이고 원문 뒤에 "지 않습니다"면 문제 / 설명에 "만기까지 보유하면 원금이 보장된다"가 있고 그 구절을 대면 통과 / 두 구절 중 앞이 없고 뒤가 있으면 뒤를 씀 / 예금자보호 근거 있음과 없음 / 틀린 숫자 / 한자
- [ ] 구현하고 통과를 본다. 전체 테스트를 돌려 예전 검사가 그대로인지 본다.
- [ ] 커밋

### Task 3: 스스로 검사

**Files:** Create `agents/self_check.py`, `tests/agents/test_self_check.py`; Modify `core/models.py`

**Interfaces:**
- Consumes: `check_claim`
- Produces (core/models.py): `Verdict = Literal["맞음","틀림","정보에 없음"]`; `SelfCheck(product_id, before, after: str | None, verdict: Verdict | None, why: str | None, quote: str | None, basis: str | None, shown: Literal["그대로","고침","원문","지움"])`; `NeedCheck(product_id, need, answer: Verdict, quote: str | None)`. `ConsultResult`에 `needs: list[str] = []`, `self_checks: list[SelfCheck] = []`, `need_checks: list[NeedCheck] = []`
- Produces (agents/self_check.py): `product_card(product) -> str`; `self_check(product, reasons: list[Reason], context: str, allowed_numbers, product_ids, needs: list[str], llm) -> tuple[list[Reason], list[SelfCheck], list[NeedCheck]]`; `customer_context(customer, question, conditions) -> str`
- 답 형식은 이유 수와 요구 수를 `min_length=max_length`로 고정해 만든다(`finetune.build.judge`와 같은 방법). 필드 순서: `quote, difference, verdict, fixed`.
- `need`의 답이 `맞음`인데 `check_quote`를 통과한 구절이 없으면 `정보에 없음`으로 바꾼다.

- [ ] 실패하는 테스트(FakeLLM): 맞음 → 그대로 / 틀림 → 고친 문장을 두 번째에 맞음 → 고침 / 두 번째도 틀림 → 원문(이유의 인용 구절) / 인용이 가짜고 두 번 다 실패 → 지움 / 맞음인데 코드 문제 → 통과시키지 않고 문제를 다음 글에 알려 줌 / 처음부터 코드 문제가 있으면 첫 글에 알려 줌 / 답이 깨지면(`LLMOutputError`) 원문 / 두 번 넘게 부르지 않음 / 모두 맞음이면 한 번만 부름 / 두 번째에는 실패한 이유만 줌
- [ ] 구현하고 통과를 본다. 커밋

### Task 4: 시험하고 합격 판정

**Files:** Modify `eval/self_check.py`, `tests/eval/test_self_check.py`; Create `docs/process/2026-12-23-self-check-trial.md`

**Interfaces:**
- Produces: `python -m eval.self_check --part dev|test [--model M] --out FILE`: 상품마다 3문장씩 묶어(고정된 순서로 섞어) `self_check`를 부르고, 화면에는 개수만, 파일에는 문장별 결과를 남긴다. 통과 = `shown == "그대로"`.

- [ ] FakeLLM으로 묶는 방법과 세는 방법을 테스트하고 구현한다.
- [ ] 서버에서 dev 24문장으로 지시문을 고친다. 고친 횟수와 점수를 모두 적는다.
- [ ] 지시문을 커밋한 뒤 test 48문장을 한 번 잰다. 고친 문장은 다른 AI가 판정한다.
- [ ] 설계 6장의 네 기준으로 판정하고 결과를 그대로 적는다. 못 넘으면 `shown`이 `그대로`나 `고침`인 이유도 원문으로 보여 주게 바꾼다. 커밋

### Task 5: 상담 흐름에 붙이기

**Files:** Modify `agents/flow.py`, `agents/run.py`, `app/decision_log.py`, `eval/service.py`, 그 테스트들; Create `agents/needs.py`, `tests/agents/test_needs.py`, `tests/agents/test_flow_self_check.py`

**Interfaces:**
- Produces: `consult(..., judge_llm: LLM | None = None, conditions: Conditions | None = None, on_step: Callable[[LogEntry], None] | None = None)`; `extract_needs(question, llm) -> list[str]`(최대 3개, 실패하면 빈 목록); `STEP_NEEDS = "꼭 원하는 것"`, `STEP_SELF_CHECK = "스스로 검사"`; `missing_needs(result) -> list[str]`(추천 중 맞는 상품이 하나도 없는 요구)
- `eval.service run --judge-model M`. `CODE_FILES`에 `rules/fact_check.py`, `agents/self_check.py`, `agents/needs.py`를 더한다. `summarize`에 `self_checks`의 `shown`별 개수를 더한다. `agents.run`은 `JUDGE_MODEL` 환경 변수를 읽는다.

- [ ] 실패하는 테스트: 넘기지 않으면 부른 횟수와 결과가 예전과 같다 / 넘기면 고친 이유가 결과와 기록에 있다 / 이유가 다 지워진 상품은 빠지고 하나도 없으면 `추천 없음` / `conditions`를 넘기면 조건을 읽지 않는다 / `on_step`이 단계 순서대로 불린다 / 요구에 맞는 상품이 없으면 `missing_needs`에 나온다
- [ ] 구현하고 전체 테스트. 커밋

### Task 6: 대화

**Files:** Create `agents/turn.py`, `app/chat.py`, `tests/agents/test_turn.py`, `tests/app/test_chat.py`

**Interfaces:**
- Produces: `read_turn(text, last_ai_message, shown: list[Product], llm) -> Turn(kind: Literal["원하는 것","상품 질문","고름","그냥 추천","그 밖"], product_number: int | None)`; `class Chat(customer, products, llm, recommend_llm, judge_llm)`: `say(text, on_step=None) -> list[Message]`, `choose(product_id)`, `add_product(product)`, 속성 `result, log`. `Message(role: Literal["고객","AI"], text, cards: list[Card] = [])` (2026-12-23에 직원 확인을 뺌, 설계 12장)
- 규칙은 설계 5장 그대로: 되묻기는 기간 → 금액 → 목적, 한 번에 하나, 모두 합쳐 두 번. 고객 말은 이어 붙인다. 추천이 요구에 맞지 않으면 먼저 알리고 물은 뒤에 보여 준다.

- [x] 실패하는 테스트: 설계 6장의 대화 10개를 FakeLLM으로
- [x] 구현하고 전체 테스트. 커밋 (61b7560)
- [ ] 직원 확인을 뺀다: `staff()`와 "직원 확인" 단계를 없애고, 고르면 기록하고 대화를 이어 간다. 테스트를 먼저 고친다

### Task 7: 화면

**Files:** Create `app/ui.py`, `tests/app/test_ui.py`; Modify `pyproject.toml`(선택 묶음 `ui`에 `gradio`), `README.md`

- [ ] 작성자가 시안에서 디자인을 고른다. 고른 시안대로 챗봇 화면과 접었다 펴는 검사 과정을 만든다(직원 칸은 없앤다).
- [x] Gradio를 `.venv`에 설치한다. 화면을 그리는 순수 함수(검사 과정 HTML, 상품 카드)를 테스트 먼저 만든다. 상품 이름과 AI 문장은 HTML로 안전하게 바꾼다.
- [ ] `python -m app.ui`로 띄워 브라우저에서 설계 5장의 장면(되묻기, 추천, 스스로 바꿈, 원금 보장 요구, 예금 넣기, 상품 고르기, 검사 과정 열고 닫기)을 눈으로 확인한다. 휴대폰 너비도 본다.
- [ ] 커밋

### Task 8: 실제 모델로 확인하고 마무리

- [ ] 대화 10개를 실제 모델로 돌려 결과를 적는다(`docs/process/2026-12-23-self-check-trial.md`에 이어서).
- [ ] 개발용 200문제로 스스로 검사를 끈 것과 켠 것을 비교한다(서버의 학습이 끝난 뒤).
- [ ] 전체 검토(다른 AI)를 받고 고친다. 체크리스트와 `CLAUDE.md`를 고친다. 커밋. push는 승인을 받은 뒤에 한다.
