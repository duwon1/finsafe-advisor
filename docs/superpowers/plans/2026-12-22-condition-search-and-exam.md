# 조건 맞춤 검색과 평가 문제 구현 계획서

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** "추천 없음"으로 버려지는 추천을 줄이고, 고객이 말한 상품 종류와 위험 선호에 맞는 상품을 후보 앞에 세우고, 고르는 실력을 잴 고정된 문제 파일과 채점기를 만든다.

**Architecture:** 모델은 바꾸지 않고 앞뒤 코드를 고친다. 조건 추출에 두 칸을 더하고, 검색 순위를 순수 함수 `build_shortlist()`가 다시 세운다. 평가는 `eval/exam.py`(문제 만들기) → 파일 고정 → `eval/score.py`(채점)로 나누고, 채점기는 실제 상담과 같은 `recommend()`와 `fact_check()`를 부른다.

**Tech Stack:** Python 3.11 이상, pydantic 2, LangGraph 1.x, ollama 0.6 이상, numpy, pytest. 새 의존성은 없다.

**Spec:** `docs/specs/2026-12-22-retrieval-and-eval-set-design.md`

**브랜치:** `feat/rag-retrieval` 끝에서 `feat/condition-search`를 만든다. RAG PR과 섞이지 않게 하려는 것이다.

**작업별 모델 (설계 7장):** Task 1, 3, 5, 6은 구현 Sonnet, 리뷰 Opus. Task 2, 4는 구현 Sonnet, 리뷰 Sonnet. Task 7은 진행자가 직접 한다. 마지막 전체 리뷰는 Opus.

## Global Constraints

- 테스트는 실제 Ollama를 부르지 않는다. 가짜는 `FakeLLM`, `FakeEmbedder`를 쓴다.
- 테스트 데이터는 `fixtures/`와 테스트가 `tmp_path`에 만드는 가짜 파일뿐이다. AI Hub 레코드를 저장소에 넣지 않는다.
- 실제 데이터를 읽는 명령은 **집계 숫자만** 출력한다. 상품 이름, 질문, 설명, 문항 ID를 출력하지 않는다.
- 문제 파일은 환경 변수 `EXAM_DIR`이 가리키는 저장소 밖 폴더에만 쓴다. `.gitignore`에 `*.jsonl`을 넣는다.
- 검증 폴더(`Validation`)는 12/27 전에는 질문이 겹치는지 비교하는 데만 쓴다. 정답은 쓰지 않고 점수도 내지 않는다.
- 프롬프트에 넣는 상품 설명은 앞 2,000자, Ollama가 읽는 길이는 16,384토큰이다.
- 적합성 대응표와 금지 표현 규칙은 바꾸지 않는다. 적합성 검사가 언제나 순서 정하기보다 먼저 돈다.
- `retriever` 없이 부른 `consult()`의 흐름과 기록 단계는 지금과 같다. 기존 테스트를 고치지 않는다.
- 사람이 보는 문구는 한국어다. 커밋 메시지는 `feat:`, `fix:`, `docs:`, `refactor:`로 시작한다. 커밋 작성자는 noreply 주소다.
- 전체 테스트는 `.venv/Scripts/python.exe -m pytest -W error`로 돌리고 경고 0이 기준이다.

## Review Focus

- **인용이 소수점이나 쉼표만 다르다("1.5%" → "15%"):** 띄어쓰기를 봐주더라도 이 인용은 지워져야 한다. (Task 1)
- **안정형 고객이 "수익 높게"라고 한다:** 6등급 밖 상품이 후보에 들어오면 안 된다. (Task 3)
- **목표 연도나 환헤지만 다른 펀드(TDF2030과 TDF2040, H와 UH):** 같은 펀드로 묶어 하나를 버리면 안 된다. (Task 3)
- **비슷한 상품이 모자란 정답:** 문제가 10개보다 짧아지지 않고, 같은 상품이 두 번 들어가지 않아야 한다. (Task 5)
- **채점이 중간에 끊긴다(1시간 넘게 돈다):** 다시 돌리면 끝난 문항은 건너뛰고 이어져야 한다. (Task 6)

---

### Task 1: 인용 대조와 빈 이유 막기

**Files:**
- Modify: `rules/fact_check.py` (`check_quote`, `fact_check`)
- Modify: `core/models.py` (`Recommendation`)
- Test: `tests/rules/test_fact_check_sentence.py`, `tests/rules/test_fact_check.py`, `tests/agents/test_recommender.py`

**Interfaces:**
- Produces:
  - `find_quote(quote: str, description: str) -> str | None`: 띄어쓰기와 따옴표를 무시하고 찾은 **설명 원문 구절**. 없으면 `None`
  - `check_quote(quote, description) -> str | None`: 서명과 사유 문구는 그대로
  - `Recommendation.reasons`: 1개 이상 (`Field(min_length=1)`)

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
DESC = '총보수는 연 1.5%이다. "투자 원금"의 손실이\n발생할 수 있다.'

@pytest.mark.parametrize("quote, source", [
    ("총보수는연 1.5%이다", "총보수는 연 1.5%이다"),
    ("투자원금의 손실이 발생할수 있다", '투자 원금"의 손실이\n발생할 수 있다'),
    ("“투자 원금”의 손실이 발생", '"투자 원금"의 손실이\n발생'),
])
def test_quote_ignores_spacing_and_quote_marks(quote, source):
    assert check_quote(quote, DESC) is None
    assert find_quote(quote, DESC) == source

@pytest.mark.parametrize("quote", ["총보수는 연 15%이다", "총보수는 연 1,5%이다", "투자 원금의 손실은 발생할 수 있다"])
def test_quote_keeps_other_characters_strict(quote):
    assert check_quote(quote, DESC) == "인용이 상품 정보에 없음"

def test_blank_quote_is_too_short():
    assert check_quote('  "" ', DESC) == "인용이 너무 짧음"
```

`tests/rules/test_fact_check.py`에 하나: F-001에 띄어쓰기를 뺀 인용 `"언제든 환매할수 있다"`를 주면 `kept[0].reasons[0].quote == "언제든 환매할 수 있다"`.
`tests/agents/test_recommender.py`에 하나: `RecommenderOutput.model_validate({"recommendations": [{"product_id": "F-001", "reasons": []}]})`가 `ValidationError`이고, `RecommenderOutput.model_json_schema()["$defs"]["Recommendation"]["properties"]["reasons"]["minItems"] == 1`.

- [ ] **Step 2: 실패를 확인한다** — `.venv/Scripts/python.exe -m pytest tests/rules tests/agents/test_recommender.py -q`, 새 테스트만 FAIL

- [ ] **Step 3: 구현한다**
  - 무시하는 글자는 공백과 `"'“”‘’` 여섯 개뿐이다. 설명에서 무시하지 않는 글자의 위치를 적어 두고, 찾은 구간을 원문 위치로 되돌려 자른다. 원문 구간은 첫 글자부터 끝 글자까지이며, 인용이 따옴표로 시작하고 원문의 바로 앞 글자도 따옴표면 그 따옴표를 포함한다.
  - 길이는 지금처럼 `len(_collapse_whitespace(quote)) < MIN_QUOTE_LEN`으로 센다. 무시하는 글자를 빼고 남은 것이 없으면 "인용이 너무 짧음"이다.
  - `fact_check`는 통과한 이유의 `quote`를 `find_quote` 결과로 바꿔 `kept`에 넣는다.

- [ ] **Step 4: 전체 테스트** — `.venv/Scripts/python.exe -m pytest -W error`, 전부 PASS

- [ ] **Step 5: 커밋** — `fix: 띄어쓰기만 다른 인용과 빈 이유 때문에 추천이 사라지던 문제`

---

### Task 2: 프롬프트가 잘리지 않게 하기

**Files:**
- Modify: `agents/llm.py`, `agents/recommender.py`
- Test: `tests/agents/test_llm.py`, `tests/agents/test_recommender.py`

**Interfaces:**
- Produces:
  - `agents.llm.NUM_CTX = 16384`
  - `OllamaLLM.last_tokens: int | None`: 마지막 호출의 `prompt_eval_count + eval_count`. 응답에 값이 없으면 `None`
  - `agents.recommender.DESCRIPTION_LIMIT = 2000`

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_ollama_llm_sets_context_and_records_tokens():
    stub = StubClient(['{"name": "a", "n": 1}'])
    llm = OllamaLLM(model="m", client=stub)
    assert llm.last_tokens is None
    llm.chat_json("s", "u", Demo)
    assert stub.calls[0]["options"]["num_ctx"] == 16384
    assert llm.last_tokens is None          # StubClient 응답에는 토큰 수가 없다

def test_last_tokens_adds_prompt_and_output():
    class Counting(StubClient):
        def chat(self, **kwargs):
            r = super().chat(**kwargs)
            r.prompt_eval_count, r.eval_count = 100, 20
            return r
    llm = OllamaLLM(model="m", client=Counting(['{"name": "a", "n": 1}']))
    llm.chat_json("s", "u", Demo)
    assert llm.last_tokens == 120

def test_prompt_cuts_long_description(customer_by_id, product_by_id):
    p = product_by_id["F-001"].model_copy(update={"description": "가" * 2000 + "나"})
    prompt = build_recommend_prompt(customer_by_id["C-A"], "질문", None, [p])
    assert "가" * 2000 in prompt and "나" not in prompt.split("설명: ")[1]
```

- [ ] **Step 2: 실패를 확인한다**
- [ ] **Step 3: 구현한다.** 자르기는 `build_recommend_prompt` 안에서만 한다. `Product.description`은 그대로 두어 사실 검증이 설명 전체를 본다.
- [ ] **Step 4: 전체 테스트** — 전부 PASS
- [ ] **Step 5: 커밋** — `fix: 실제 상품 프롬프트가 잘리지 않게 읽는 길이를 늘리고 설명 길이를 제한`

---

### Task 3: 맞는 상품을 먼저 세우기

**Files:**
- Modify: `core/models.py`, `core/catalog.py`, `agents/extractor.py`, `agents/flow.py` (`retrieve`)
- Create: `search/shortlist.py`
- Test: `tests/core/test_catalog.py`, `tests/search/test_shortlist.py`, `tests/agents/test_extractor.py`, `tests/agents/test_flow_retrieval.py`

**Interfaces:**
- Consumes: `rules.suitability.MIN_ALLOWED_GRADE`, `LOWEST_RISK_GRADE`; `Retriever.top_k(query, products, k)` (서명을 바꾸지 않는다)
- Produces:
  - `core.models.ProductType = Literal["퇴직연금", "주식형", "재간접", "채권형", "단기금융", "파생형"]`, `RiskPreference = Literal["높게", "낮게"]`
  - `Conditions.product_type: ProductType | None = None`, `Conditions.risk_preference: RiskPreference | None = None`
  - `core.catalog.fund_family(name: str) -> str`
  - `search.shortlist.preferred_grades(risk_type: RiskType, preference: RiskPreference) -> set[int]`
  - `search.shortlist.match_count(product: Product, conditions: Conditions, risk_type: RiskType) -> int`
  - `search.shortlist.build_shortlist(ranked: list[Product], conditions: Conditions, risk_type: RiskType, k: int) -> list[Product]`

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
# tests/core/test_catalog.py
@pytest.mark.parametrize("a, b", [
    ("가짜 성장 증권투자신탁(주식) C-e", "가짜 성장 증권투자신탁(주식)A"),
    ("가짜 성장 증권투자신탁(주식)종류A", "가짜 성장 증권투자신탁(주식) 종류C-P2e"),
    ("가짜 성장 펀드 ClassA", "가짜 성장 펀드(C1)"),
    ("가짜 성장 펀드(H) A", "가짜 성장 펀드(H)Ce"),
])
def test_share_classes_have_same_family(a, b):
    assert fund_family(a) == fund_family(b)

@pytest.mark.parametrize("a, b", [
    ("가짜 TDF2030", "가짜 TDF2040"),
    ("가짜 TDF2030 C-e", "가짜 TDF2040 C-e"),
    ("가짜 글로벌 펀드(H)", "가짜 글로벌 펀드(UH)"),
    ("가짜 법인 MMF", "가짜 법인 ETF"),
])
def test_different_funds_stay_apart(a, b):
    assert fund_family(a) != fund_family(b)
```

```python
# tests/search/test_shortlist.py
@pytest.mark.parametrize("risk_type, high, low", [
    ("공격투자형", {1, 2, 3}, {4, 5, 6}),
    ("적극투자형", {2, 3}, {5, 6}),
    ("위험중립형", {4}, {6}),
    ("안정추구형", {5}, {6}),
    ("안정형", {6}, {6}),
])
def test_preferred_grades(risk_type, high, low):
    assert preferred_grades(risk_type, "높게") == high
    assert preferred_grades(risk_type, "낮게") == low

def p(pid, ptype, grade, name=None):
    return Product(product_id=pid, category="증권", product_type=ptype,
                   product_name=name or f"가짜 펀드 {pid}", company="", risk_grade=grade, description="설명")

RANKED = [p("1", "채권형", 5), p("2", "주식형", 5), p("3", "채권형", 2), p("4", "주식형", 2), p("5", "주식형", 3)]

def ids(products):
    return [x.product_id for x in products]

def test_more_matches_first_then_similarity_order():
    both = Conditions(product_type="주식형", risk_preference="높게")
    assert ids(build_shortlist(RANKED, both, "적극투자형", 5)) == ["4", "5", "2", "3", "1"]

def test_no_conditions_keeps_similarity_order():
    assert ids(build_shortlist(RANKED, Conditions(), "적극투자형", 3)) == ["1", "2", "3"]

def test_fills_with_the_rest_when_matches_run_out():
    c = Conditions(product_type="파생형")
    assert ids(build_shortlist(RANKED, c, "적극투자형", 3)) == ["1", "2", "3"]

def test_one_share_class_per_fund():
    ranked = [p("1", "주식형", 2, "가짜 성장(주식)A"), p("2", "주식형", 2, "가짜 성장(주식)C-e"), p("3", "주식형", 2, "가짜 배당(주식)A")]
    assert ids(build_shortlist(ranked, Conditions(), "적극투자형", 3)) == ["1", "3"]
```

`tests/agents/test_flow_retrieval.py`에 두 개를 더한다.
- `Conditions`에 `product_type="채권형"`을 넣으면 C-C(공격투자형)의 후보 앞쪽이 가상 상품 중 `product_type == "채권형"`인 것들이고, 판단 기록 "후보 검색" detail에 `product_type`, `risk_preference`, `matched`(후보마다 맞은 개수의 목록)가 있다.
- C-A(안정형)가 `risk_preference="높게"`여도 후보의 위험등급은 6 또는 None뿐이다.

`tests/agents/test_extractor.py`에 두 개를 더한다.
- `needs_more_info(Conditions(product_type="주식형", risk_preference="높게"))`는 True다.
- `EXTRACT_SYSTEM_PROMPT`에 여섯 종류 이름과 `product_type`, `risk_preference`가 모두 있다.

- [ ] **Step 2: 실패를 확인한다**
- [ ] **Step 3: 구현한다**
  - `fund_family`: `normalize_name` 뒤 이름 끝의 클래스 표기 **하나만** 지운다. 표기는 괄호와 `종류/클래스/Class`가 붙을 수 있는 `[A-Z]{1,2}\d?[a-z]?(-[A-Za-z0-9]{1,5})?`이고, 바로 앞이 영문자나 숫자면 표기가 아니다. `H`와 `UH`는 환헤지 표시라 지우지 않는다.
  - `preferred_grades`: 허용 등급 목록에서 `max(1, 개수 // 2)`개를 위험한 쪽 끝이나 안전한 쪽 끝에서 센다.
  - `build_shortlist`: `match_count` 내림차순 안정 정렬 → 펀드마다 첫 상품만 → 앞에서 k개.
  - `retrieve` 노드: `retriever.top_k(question, allowed, len(allowed))`로 전체 순위를 받아 `build_shortlist`에 넘긴다. 제외 상품 5개를 뽑는 부분은 그대로 둔다.
  - 추출 프롬프트: 다섯 가지를 뽑는다. 종류는 여섯 이름 중 하나만, 둘 이상이면 먼저 말한 하나. "수익 높게"는 높게, "안전하게"는 낮게. 투자성향 이름(안정형, 적극투자형 등)만 보고 위험 선호를 정하지 않는다. 질문에 없으면 null.
  - 새 두 칸은 추천 프롬프트에 넣지 않는다.
- [ ] **Step 4: 전체 테스트** — 전부 PASS
- [ ] **Step 5: 커밋** — `feat: 고객이 말한 상품 종류와 위험 선호에 맞는 후보를 먼저 세운다`

---

### Task 4: 조건 추출과 후보 확인 명령

**Files:**
- Create: `fixtures/condition_questions.json`, `eval/condition_check.py`
- Modify: `eval/retrieval_recall.py` (`measure`, `main`), `fixtures/README.md`
- Test: `tests/eval/test_condition_check.py`, `tests/eval/test_retrieval_recall.py`

**Interfaces:**
- Consumes: Task 3의 `build_shortlist`, `preferred_grades`, `extract_conditions`, `open_retriever()`
- Produces:
  - `eval.condition_check.ConditionCase(question, risk_type, product_type, risk_preference)`, `load_cases() -> list[ConditionCase]`
  - `measure_cases(cases, products, retriever, llm, k: int = 10) -> dict`
  - `measure(labels, products, retriever, ks, llm=None)`: `llm`을 주면 조건을 뽑아 `build_shortlist` 순서로 센다. 안 주면 지금과 같다. CLI는 `--with-conditions`

질문 20개는 아래 그대로 쓴다. 모두 지어낸 문장이다. 추출 프롬프트의 예문으로 옮겨 쓰지 않는다.

| 질문 | 투자성향 | 종류 | 선호 |
| --- | --- | --- | --- |
| 은퇴까지 15년 남았는데 여윳돈 2천만 원을 어디에 두면 좋을까요? | 위험중립형 | - | - |
| 전세 보증금으로 쓸 5천만 원을 2년 동안 맡길 상품을 추천해 주세요. | 안정추구형 | - | - |
| 아이 대학 등록금을 마련하려고 모은 1,200만 원이 있습니다. 알맞은 상품이 있나요? | 적극투자형 | - | - |
| 저는 공격투자형으로 나왔습니다. 500만 원을 3년 맡길 상품을 골라 주세요. | 공격투자형 | - | - |
| 채권에 투자하는 상품으로 3천만 원을 1년 넣고 싶어요. | 안정추구형 | 채권형 | - |
| 퇴직연금 계좌에 담을 상품을 찾습니다. 10년은 둘 생각이에요. | 위험중립형 | 퇴직연금 | - |
| 주식에 투자하는 펀드로 700만 원을 5년 묻어 두려고 해요. | 적극투자형 | 주식형 | - |
| 여러 펀드에 나눠 담는 재간접 상품에 1천만 원을 넣어 보고 싶습니다. | 적극투자형 | 재간접 | - |
| 석 달 뒤에 쓸 4천만 원이라 MMF 같은 단기금융 상품이 필요해요. | 안정형 | 단기금융 | - |
| 파생상품에 투자하는 펀드가 궁금합니다. 300만 원, 1년 정도요. | 공격투자형 | 파생형 | - |
| 손실이 나도 괜찮으니 크게 벌 수 있는 쪽으로 1천만 원을 3년 굴려 주세요. | 공격투자형 | - | 높게 |
| 원금이 줄어드는 게 무서워요. 2천만 원을 되도록 안정적으로 1년 굴리고 싶어요. | 위험중립형 | - | 낮게 |
| 5년 뒤 집을 살 돈이라 변동이 작은 상품이면 좋겠습니다. | 적극투자형 | - | 낮게 |
| 기대수익이 큰 상품 위주로 10년 투자하고 싶습니다. | 적극투자형 | - | 높게 |
| 위험을 줄이는 게 먼저예요. 800만 원을 2년 맡길게요. | 공격투자형 | - | 낮게 |
| 주식형 펀드 중에서 수익을 크게 노리는 상품에 600만 원을 5년 넣을래요. | 공격투자형 | 주식형 | 높게 |
| 채권형 가운데서도 제일 안전한 쪽으로 3천만 원을 2년 두고 싶어요. | 위험중립형 | 채권형 | 낮게 |
| 퇴직연금인데 은퇴가 20년 남아서 공격적으로 굴리고 싶습니다. | 적극투자형 | 퇴직연금 | 높게 |
| 퇴직연금에 넣을 1억 원, 3년 뒤면 퇴직이라 보수적으로 가고 싶어요. | 안정추구형 | 퇴직연금 | 낮게 |
| 재간접 펀드로 하되 위험이 낮은 걸로 1천5백만 원을 3년 맡기려고요. | 위험중립형 | 재간접 | 낮게 |

- [ ] **Step 1: 실패하는 테스트를 쓴다**
  - `load_cases()`는 20개이고, 조건 없음 4, 종류만 6, 선호만 5, 둘 다 5개다.
  - `measure_cases`: 가상 상품과 `FakeEmbedder`, `FakeLLM`으로 문항 2개를 돌려 `cases == 2`, `both_correct`, `type_correct`, `preference_correct`, `matched_before`, `matched_after`를 손으로 센 값과 비교한다. `matched_*`는 후보 k개 중 **기대 조건을 모두** 만족하는 상품 수의 평균이고, 기대 조건이 없는 문항은 평균에서 뺀다. 고치기 전은 `retriever.top_k(question, allowed, k)`, 고친 뒤는 추출한 조건으로 부른 `build_shortlist`다.
  - 추출이 `LLMOutputError`면 틀린 것으로 세고, 고친 뒤 후보는 빈 `Conditions()`로 만든다.
  - `measure(..., llm=FakeLLM([...]))`가 조건에 맞는 정답을 `llm=None`일 때보다 앞에 놓는 예 하나.
- [ ] **Step 2: 실패를 확인한다**
- [ ] **Step 3: 구현한다.** `python -m eval.condition_check`는 `open_retriever()`와 `OllamaLLM()`으로 돌고 집계 JSON 한 줄만 찍는다.
- [ ] **Step 4: 전체 테스트** — 전부 PASS
- [ ] **Step 5: 커밋** — `feat: 조건 추출과 후보 일치를 재는 명령과 질문 20개`

---

### Task 5: 문제 만들기

**Files:**
- Create: `eval/exam.py`
- Modify: `.gitignore` (`*.jsonl`)
- Test: `tests/eval/test_exam.py`

**Interfaces:**
- Consumes: `Label`, `load_labels`, `load_aihub_securities`, `normalize_name`, `fund_family`, `is_suitable`
- Produces:
  - `ExamItem(BaseModel)`: `item_id: str`(공백 지운 질문의 sha1 앞 12자), `question: str`, `risk_type: RiskType`, `gold_ids: list[str]`, `candidate_ids: list[str]`(섞은 순서), `unsuitable_ids: list[str]`
  - `build_item(question: str, risk_type: RiskType, golds: list[Product], products: list[Product], seed: int) -> ExamItem`
  - `build_sets(labels: list[Label], products: list[Product], seed: int = 0, exclude_questions: set[str] = frozenset(), dev_size: int = 200, tune_size: int = 100) -> tuple[dict[str, list[ExamItem]], dict[str, int]]`: 묶음 이름은 `dev`, `tune`, `train`
  - `build_test(labels, products, seed) -> tuple[list[ExamItem], dict[str, int]]`: 부적합 정답을 남긴다
  - `random_f1(picked: int, gold: int, pool: int) -> float` = `2 * picked * gold / (pool * (picked + gold))`
  - `shortcut_scores(items, train_items, products) -> dict[str, float]`: 키는 `similar_name`, `rare_attr`, `common_attr`, `popular`, `random`
  - `save_items(path, items)`, `load_items(path) -> list[ExamItem]`, `exam_dir() -> Path`(`EXAM_DIR`이 없거나 저장소 안이면 `RuntimeError`)

**규칙 (설계 4장)**
- 권할 수 있는 상품이 정답을 포함해 10개다. 공격투자형이 아니면 권하면 안 되는 상품 3개를 더한다. `build_test`에서 부적합 정답은 이 3개에 넣어 센다(부적합 정답이 3개보다 많으면 그만큼).
- 비슷한 오답은 정답의 (종류, 등급)마다 돌아가며 하나씩 뽑는다. 모자라면 남은 자리를 권할 수 있는 상품에서 무작위로 채운다.
- 한 문제 안에서 오답끼리, 오답과 정답 사이에 `fund_family`가 겹치지 않는다. 정답끼리 겹치는 것은 라벨 그대로 둔다.
- 난수는 `random.Random(f"{seed}:{item_id}")`다.
- 이름이 같은 상품이 둘이면 `product_id`가 앞선 것을 정답으로 쓴다.
- 빼는 이유와 순서: `no_risk`(투자성향 없음) → `overlap`(`exclude_questions`에 있음) → `duplicate`(앞에 나온 질문) → `unlinked` → `too_many_gold`(4개 초과) → `unsuitable_gold`. 먼저 걸린 이유 하나로만 센다. 질문 비교는 공백을 지우고 한다.
- 쓸 수 있는 라벨을 `item_id` 순으로 세운 뒤 `random.Random(seed)`로 섞어 앞 200개가 `dev`, 다음 100개가 `tune`, 나머지가 `train`이다.
- 꼼수는 권할 수 있는 상품에서 2개를 고른다. `similar_name`은 다른 후보와 앞부분이 가장 길게 같은 이름, `rare_attr`과 `common_attr`은 (종류, 등급)이 후보 안에서 가장 드문 것과 흔한 것, `popular`는 `train_items`에서 정답으로 많이 나온 것이다. 동점은 후보 순서대로다. `random`은 `random_f1(2, 정답 수, 10)`의 평균이다.

- [ ] **Step 1: 실패하는 테스트를 쓴다.** 상품은 테스트가 만든다(종류 2 × 등급 6 × 펀드 8개쯤, 일부는 클래스 두 개).
  - 적극투자형 정답 2개: 권할 수 있는 상품 10개, 부적합 3개, 정답 모두 포함, ID 중복 없음, 부적합은 모두 1등급
  - 공격투자형: 후보 10개, `unsuitable_ids == []`
  - 정답 둘이 (주식형, 2)와 (채권형, 5)이면 비슷한 오답이 4개씩이다
  - 정답과 (종류, 등급)이 같은 상품이 하나도 없어도 후보가 10개다
  - 오답에 정답의 다른 클래스가 없고, 오답끼리 같은 펀드가 없다
  - 같은 입력은 같은 결과이고, 라벨 하나를 빼도 남은 문항의 `candidate_ids`는 그대로다. 시드가 다르면 달라진다
  - `build_sets`: 빼는 이유마다 라벨 하나씩 넣어 개수를 확인하고, 세 묶음의 질문이 겹치지 않는다
  - `build_test`: 부적합 정답이 `gold_ids`와 `unsuitable_ids`에 모두 있고 부적합은 모두 3개다
  - `random_f1(2, 2, 10) == 0.2`, 정답이 자주 나온 상품을 고르는 `popular` 점수를 손으로 센 값과 비교하는 예 하나
  - `exam_dir()`이 저장소 안 경로를 거절한다. `save_items` → `load_items`가 같다
- [ ] **Step 2: 실패를 확인한다**
- [ ] **Step 3: 구현한다.** CLI는 `python -m eval.exam build [--seed 0]`(dev, tune, train을 쓰고 뺀 수, 묶음 크기, 꼼수 점수, 파일마다 sha256을 JSON 한 줄로 찍는다)과 `python -m eval.exam build-test --seed N`이다. 이미 있는 파일은 덮어쓰지 않고 2를 돌려준다. `build`는 검증 폴더 라벨에서 질문만 꺼내 `exclude_questions`로 넘긴다.
- [ ] **Step 4: 전체 테스트** — 전부 PASS
- [ ] **Step 5: 커밋** — `feat: 정답과 비슷한 오답을 섞은 고정 평가 문제 만들기`

---

### Task 6: 채점기

**Files:**
- Create: `eval/score.py`
- Test: `tests/eval/test_score.py`

**Interfaces:**
- Consumes: Task 5의 `ExamItem`, `load_items`, `random_f1`, `exam_dir`; `extract_conditions`, `condition_numbers`, `recommend`, `fact_check`; `NUM_CTX`, `OllamaLLM.last_tokens`
- Produces:
  - `f1(picked: set[str], gold: set[str]) -> float`
  - `Row(BaseModel)`: `item_id, risk_type, picked: int, gold: int, f1_select, f1_final, f1_random, no_recommendation: bool, format_error: bool, hit_limit: bool, no_conditions: bool, unseen_gold: bool, seconds: float`
  - `score_item(item, conditions, by_id, llm, train_golds: set[str]) -> Row`
  - `summarize(rows: list[Row]) -> dict`

**규칙**
- 조건은 `<묶음>.conditions.jsonl`에 문항마다 한 줄씩 덧붙인다. 이미 있는 문항은 건너뛴다. 추출이 형식 오류면 빈 `Conditions()`를 넣고 개수를 센다.
- 점수도 `<묶음>.<이름표>.rows.jsonl`에 한 줄씩 덧붙이고, 다시 돌리면 끝난 문항은 건너뛴다.
- 고객은 `Customer(customer_id="exam", label="평가", gender="언급 없음", age="언급 없음", job="언급 없음", risk_type=...)`다.
- 후보는 `candidate_ids` 순서를 지키고 `check_suitability`로 거른 것만 `recommend`에 준다. 세 조건이 모두 비어도 고르게 한다(`no_conditions=True`).
- `f1_select`는 `recommend`가 돌려준 ID 전부로, `f1_final`은 `fact_check`의 `kept`로 센다. 후보에 없는 ID도 고른 것으로 세서 점수를 깎는다.
- `LLMOutputError`면 `format_error=True`, 두 F1은 0이다. `f1_random`은 `random_f1(max(1, picked), gold, 거른 후보 수)`다.
- `no_recommendation`은 하나 이상 골랐는데 `kept`가 빈 경우다. `hit_limit`은 `last_tokens >= NUM_CTX`다.
- `unseen_gold`는 정답이 `train_golds`에 하나도 없는 경우다.
- `summarize`는 전체, 투자성향별, `unseen_gold`만의 문항 수와 평균 F1 세 가지, 불리언 칸의 개수, 평균 시간을 낸다. 문항 ID는 내지 않는다.

- [ ] **Step 1: 실패하는 테스트를 쓴다.** 가상 상품과 `FakeLLM`으로 한다.
  - `f1({"a","b"}, {"a","c"}) == 0.5`, `f1(set(), {"a"}) == 0.0`
  - 둘 다 맞게 골랐지만 하나의 인용이 원문에 없으면 `f1_select == 1.0`, `f1_final`은 하나만 남은 값이다
  - 모든 인용이 틀리면 `no_recommendation`이 True이고 `f1_final == 0`
  - 형식 오류면 두 F1이 0이고 `format_error`만 True
  - 부적합 상품은 `FakeLLM`이 받은 프롬프트에 없고, 프롬프트에 "고객 나이: 언급 없음"이 있다
  - 두 문항 중 첫 문항까지 저장된 파일로 다시 돌리면 LLM 호출이 한 문항 몫뿐이다
  - `summarize` 결과를 손으로 센 값과 비교하고, 출력에 `item_id`가 없다
- [ ] **Step 2: 실패를 확인한다**
- [ ] **Step 3: 구현한다.** CLI는 `python -m eval.score --set dev --name before [--model M]`이고 집계 JSON 한 줄만 찍는다. 조건 추출은 언제나 기본 모델로, 고르기는 `--model`로 한다.
- [ ] **Step 4: 전체 테스트** — 전부 PASS
- [ ] **Step 5: 커밋** — `feat: 고르는 단계와 사실 검증 뒤 점수를 나눠 재는 채점기`

---

### Task 7: 데스크톱에서 재고 문서 맞추기 (진행자)

**Files:**
- Create: `docs/process/2026-12-22-condition-search-and-exam.md`
- Modify: `docs/specs/2026-12-18-finance-recommendation-design.md` 5·6장, `docs/specs/2026-12-21-finetune-rag-plan.md` 2·3장, `CLAUDE.md`, `docs/mini-project-checklist.md`

- [ ] **Step 1:** 브랜치를 데스크톱으로 옮기고 전체 테스트를 돌린다. 기대: 전부 PASS
- [ ] **Step 2:** `eval.condition_check`를 돌린다. 합격: `both_correct`가 18 이상. 못 미치면 추출 프롬프트만 고치고 다시 재며, 몇 번 고쳤는지 기록한다.
- [ ] **Step 3:** `eval.retrieval_recall --split Training --limit 200 --seed 0 --with-conditions`를 한 번 돌린다. 참고 숫자로만 적는다.
- [ ] **Step 4:** `eval.exam build`를 돌린다. `similar_name`, `rare_attr`, `common_attr` 중 하나라도 `random`보다 0.05 넘게 높으면 멈추고 만드는 규칙을 고친다. 통과하면 sha256을 기록해 파일을 고정한다. 이 뒤로는 다시 만들지 않는다.
- [ ] **Step 5:** `eval.score --set dev --name before`를 백그라운드로 돌린다(약 1시간 반). 추천 없음 비율, 형식 오류, F1 세 가지, `hit_limit` 수를 기록한다.
- [ ] **Step 6:** 기록 문서를 쓰고, 설계 문서와 파인튜닝 계획, `CLAUDE.md`를 설계 8장대로 고친다. 커밋: `docs: 조건 맞춤 검색과 평가 문제 측정 결과`

## 다음 계획으로 넘기는 것

- A(LLM 단독) 채점, 적합성 위반률, 부적합 정답을 뺀 F1, 틀린 설명률, 사람 판정, 시험용 문제 만들기는 평가 계획서(2/3)에서 한다. `build_test`와 채점 규칙은 이 계획에서 만든 것을 그대로 쓴다.
- 학습용 이유 문장 만들기와 학습은 파인튜닝 계획서에서 한다.
