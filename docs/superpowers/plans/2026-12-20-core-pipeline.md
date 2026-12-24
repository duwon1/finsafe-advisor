# 추천 흐름(가상 데이터) 구현 계획서

> 2026-12-24에 바뀜: 여기서 만든 금지 표현 검사(`find_banned`, Task 4)를 없앴다([설계 14장](../../specs/2026-12-23-self-judging-chat-design.md)).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 가상 고객과 가상 상품으로 "위험 성향 확인 → 조건 추출 → 적합성 검사 → 추천 → 사실 검증 → 판단 기록"이 끝까지 도는 추천 흐름과, 그것을 한 번 돌려 보는 명령을 만든다.

**Architecture:** 판정(적합성, 사실 검증)은 `rules/`의 순수 함수가 하고, LLM 호출(조건 추출, 추천)은 `agents/`가 `LLM` 인터페이스로만 한다. 테스트는 미리 정한 응답을 돌려주는 `FakeLLM`을 쓰고, 실제 Ollama는 `OllamaLLM`이 맡는다. `agents/flow.py`가 LangGraph로 단계를 잇고, 단계마다 `app/decision_log.py`에 기록을 남긴다.

**Tech Stack:** Python 3.11 이상, pydantic 2, LangGraph 1.x, ollama(파이썬 클라이언트) 0.6 이상, pytest

**Spec:** `docs/specs/2026-12-18-finance-recommendation-design.md` (승인 2026-12-20, 평가 범위는 설계대로 전부)

**계획서 나누기:** 설계를 세 계획서로 나눈다. 이 계획서(1/3)는 실제 데이터 없이 만들 수 있는 추천 흐름이다. 2/3 평가와 3/3 상담 화면은 이 문서 끝의 「다음 계획서」를 본다.

**브랜치:** `feat/fixtures`에서 `feat/core-pipeline`을 만들어 작업한다(가상 데이터 파일이 `feat/fixtures`에만 있다).

**작업별 모델 (설계 7장):** Task 2~4(`rules/`)는 구현 Sonnet, 리뷰 Opus. Task 5~7, 9(`agents/`)는 구현 Sonnet, 리뷰 Sonnet. Task 1, 8, 10은 구현 Haiku, 리뷰 Sonnet. 마지막 전체 리뷰는 Opus.

## Global Constraints

- Python 3.11 이상. 이 계획서의 의존성은 `pydantic>=2`, `langgraph>=1.0`, `ollama>=0.6`, 개발용 `pytest>=8`뿐이다. FastAPI와 Gradio는 3/3 계획서에서 넣는다.
- 테스트는 실제 Ollama를 부르지 않는다. 실제 호출 테스트는 `@pytest.mark.ollama`를 달고, 환경 변수 `RUN_OLLAMA_TESTS=1`일 때만 돈다.
- 개발과 테스트 데이터는 `fixtures/`뿐이다. 이 계획서에는 AI Hub 데이터를 읽는 코드가 없다 (설계 8장).
- LLM은 Ollama 로컬 모델이다. 기본 모델 이름은 `qwen3.5:9b`(Ollama 기본 4비트, 생각 모드 끔)이고 환경 변수 `OLLAMA_MODEL`로 바꾼다 (설계 9장).
- 적합성 제외의 근거 문구는 `"금융소비자보호법 제17조 제3항"`, 사실 검증 금지 표현의 근거는 `"금융소비자보호법 제19조 제3항"`이다.
- 적합성 대응표와 금지 표현 목록에는 출처를 코드 주석으로 적는다.
- 사람이 보는 문구(제외 사유, 안내 메시지, 기록)는 한국어다.
- 판단 기록은 JSON 파일이다. 기본 폴더는 `logs/decisions`(이미 `.gitignore`에 있음)이고 환경 변수 `DECISION_LOG_DIR`로 바꾼다.
- 커밋 메시지는 `feat:`, `fix:`, `docs:`, `refactor:`, `style:`로 시작한다.

## Review Focus

- **LLM이 JSON이 아니거나 형식이 틀린 답을 낸다:** 한 번 다시 묻고, 또 틀리면 상담이 멈추지 않고 상태 `"오류"`와 안내 문구로 끝나야 한다. (Task 5, Task 9)
- **LLM이 후보에 없는 상품을 추천한다(지어낸 ID, 적합성에서 뺀 상품):** 그 추천은 화면에 나가지 않고 `"후보에 없는 상품"`으로 빠져야 한다. (Task 4, Task 9)
- **추천 이유에 고객이 말한 숫자("3년", "3천만 원")가 들어간다:** 상품 정보에 없는 숫자라도 고객 질문과 추출 조건에서 온 숫자는 틀린 설명이 아니다. (Task 3, Task 6)
- **바른 위험 고지를 금지 표현으로 지운다("원금이 보장되지 않습니다"):** 부정형은 금지 표현이 아니다. 지우면 오히려 설명의무를 어긴다. (Task 4)
- **적합성 검사에서 후보가 모두 빠진다:** 추천 LLM을 부르지 않고 `"추천 없음"`으로 끝나야 한다. (Task 9)

---

## 작성자 PC 작업 (Claude 작업과 함께 진행)

Claude의 작업과 서로 기다리지 않는다. 결과는 2/3 평가 계획서를 쓰는 데 필요하므로 **12/22까지** Claude에게 알려 준다.

- [ ] 데스크톱에 Ollama 설치, `ollama pull qwen3.5:9b`, `ollama run qwen3.5:9b "안녕하세요"`로 한국어 응답 확인
- [ ] **기준선 B 확인 (먼저 한다):** AI Hub 「AI 모델 다운로드」로 받은 파일이 전체 모델인지 LoRA 어댑터인지, 파일 형식(safetensors, GGUF 등)과 크기를 확인한다. RTX 3070(8GB)에서 4비트로 불러와 질문 하나에 답하는지 시험한다. 되면 걸린 시간, 안 되면 오류 메시지를 알려 준다.
- [ ] AI Hub 데이터를 받았으면 `python tools/inspect_schema.py <데이터 폴더>` 출력을 붙여 준다(필드 이름과 집계만 나온다).

---

### Task 1: 프로젝트 뼈대, 공통 데이터 모델, 가상 데이터 불러오기

**Files:**
- Create: `pyproject.toml`, `core/__init__.py`, `core/models.py`, `core/fixtures.py`, `rules/__init__.py`, `agents/__init__.py`, `app/__init__.py`
- Create: `tests/conftest.py`, `tests/core/test_fixtures.py`

**Interfaces:**
- Produces (`core/models.py`, 모두 pydantic `BaseModel`):
  - `RiskType = Literal["안정형", "안정추구형", "위험중립형", "적극투자형", "공격투자형"]`
  - `Product(product_id: str, category: Literal["증권", "보험"], product_type: str, product_name: str, company: str, risk_grade: int | None = None (1~6, 범위 밖이면 ValidationError), risk_label: str | None = None, principal_protected: bool = False, total_fee_pct: float | None = None, description: str)`
  - `DemoQuestion(scenario: str, question: str)`
  - `Customer(customer_id: str, label: str, gender: str, age: str, job: str, risk_type: RiskType | None = None, demo_questions: list[DemoQuestion] = [])`
  - `Conditions(purpose: str | None = None, period_months: int | None = None, amount_won: int | None = None)`
  - `Reason(text: str, quote: str)`, `Recommendation(product_id: str, reasons: list[Reason])`
  - `Exclusion(product_id: str, product_name: str, reason: str, basis: str)`
  - `RemovedSentence(product_id: str, text: str, reason: str)`, `DroppedRecommendation(product_id: str, reason: str)`
  - `Status = Literal["추천", "추가 질문", "진단 요청", "추천 없음", "오류"]`
  - `ConsultResult(status: Status, customer_id: str, question: str, conditions: Conditions | None = None, exclusions: list[Exclusion] = [], recommendations: list[Recommendation] = [], removed_sentences: list[RemovedSentence] = [], dropped: list[DroppedRecommendation] = [], message: str | None = None, log: dict = {})`
- Produces (`core/fixtures.py`): `FIXTURES_DIR: Path`(레포의 `fixtures/`), `load_products(path: Path | None = None) -> list[Product]`, `load_customers(path: Path | None = None) -> list[Customer]`, `get_customer(customer_id: str) -> Customer`(없으면 `KeyError`)
- Produces (`tests/conftest.py`): 픽스처 `products -> list[Product]`, `product_by_id -> dict[str, Product]`, `customer_by_id -> dict[str, Customer]`. `ollama` 표시 테스트는 `RUN_OLLAMA_TESTS != "1"`이면 건너뛴다.

- [ ] **Step 1: `pyproject.toml` 작성**

프로젝트 이름 `finrec`, `requires-python = ">=3.11"`, 의존성은 Global Constraints대로, `[project.optional-dependencies] dev = ["pytest>=8"]`. 패키지는 `core`, `rules`, `agents`, `app`. pytest 설정: `testpaths = ["tests"]`, `markers = ["ollama: 실제 Ollama 서버가 필요한 테스트"]`.

- [ ] **Step 2: 실패하는 테스트 작성** (`tests/core/test_fixtures.py`)

```python
def test_load_products_reads_all_fixture_products():
    by_id = {p.product_id: p for p in load_products()}
    assert len(by_id) == 12
    assert by_id["F-010"].risk_grade == 1
    assert by_id["F-012"].risk_grade is None
    assert not any(p.principal_protected for p in by_id.values())

def test_load_customers_keeps_missing_risk_type():
    by_id = {c.customer_id: c for c in load_customers()}
    assert by_id["C-A"].risk_type == "안정형"
    assert by_id["C-D"].risk_type is None
    assert by_id["C-C"].demo_questions[1].scenario == "조건 부족 (추가 질문)"

def test_product_rejects_grade_outside_1_to_6():
    with pytest.raises(ValidationError):
        Product(product_id="X", category="증권", product_type="주식형",
                product_name="X", company="X", risk_grade=7, description="X")

def test_get_customer_unknown_id_raises_key_error():
    with pytest.raises(KeyError):
        get_customer("C-Z")
```

- [ ] **Step 3: 실패 확인** — `pip install -e ".[dev]"` 후 `pytest tests/core -v` → `ModuleNotFoundError`로 FAIL
- [ ] **Step 4: `core/models.py`, `core/fixtures.py`, `tests/conftest.py` 구현** (빈 `__init__.py`들 포함)
- [ ] **Step 5: 통과 확인** — `pytest tests/core -v` → 4 passed
- [ ] **Step 6: 커밋** — `git commit -m "feat: 프로젝트 뼈대와 공통 데이터 모델, 가상 데이터 불러오기"`

---

### Task 2: 적합성 검사

**Files:**
- Create: `rules/suitability.py`
- Test: `tests/rules/test_suitability.py`

**Interfaces:**
- Consumes: `Product`, `RiskType`, `Exclusion` (Task 1)
- Produces:
  - `MIN_ALLOWED_GRADE: dict[RiskType, int] = {"공격투자형": 1, "적극투자형": 2, "위험중립형": 4, "안정추구형": 5, "안정형": 6}` (상품 등급 숫자가 이 값 이상이면 허용)
  - `SUITABILITY_BASIS = "금융소비자보호법 제17조 제3항"`
  - `is_subject(product: Product) -> bool`: 증권은 항상 대상. 보험은 `risk_grade`가 있을 때(투자형 보험)만 대상 (설계 5장 「적합성 규칙」)
  - `is_suitable(risk_type: RiskType, product: Product) -> bool`: 대상이 아니면 `True`, 대상인데 등급이 없으면 `False`
  - `SuitabilityResult(allowed: list[Product], exclusions: list[Exclusion])` (pydantic)
  - `check_suitability(risk_type: RiskType, products: list[Product]) -> SuitabilityResult`: 입력 순서 유지
  - 제외 사유 문구: 등급 초과 `f"상품 위험 {등급}등급, {risk_type} 허용 범위({범위}) 밖"`(범위는 최소 등급이 6이면 `"6등급"`, 아니면 `"{최소}~6등급"`), 등급 없음 `"위험등급 정보 없음"`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def make(grade, category="증권"):
    return Product(product_id="X", category=category, product_type="t", product_name="X",
                   company="X", risk_grade=grade, description="X")

@pytest.mark.parametrize("risk_type, lowest_ok", [
    ("공격투자형", 1), ("적극투자형", 2), ("위험중립형", 4), ("안정추구형", 5), ("안정형", 6)])
def test_grade_boundary(risk_type, lowest_ok):
    assert is_suitable(risk_type, make(lowest_ok))
    assert is_suitable(risk_type, make(6))
    if lowest_ok > 1:
        assert not is_suitable(risk_type, make(lowest_ok - 1))

def test_protection_insurance_is_not_subject(product_by_id):
    assert not is_subject(product_by_id["F-012"])
    assert is_suitable("안정형", product_by_id["F-012"])

def test_variable_insurance_is_checked(product_by_id):
    assert not is_suitable("위험중립형", product_by_id["F-011"])

def test_securities_without_grade_is_excluded():
    result = check_suitability("공격투자형", [make(None)])
    assert result.allowed == []
    assert result.exclusions[0].reason == "위험등급 정보 없음"

def test_stable_customer_on_fixtures(products):
    result = check_suitability("안정형", products)
    assert [p.product_id for p in result.allowed] == ["F-001", "F-002", "F-012"]
    assert len(result.exclusions) == 9
    f008 = next(e for e in result.exclusions if e.product_id == "F-008")
    assert f008.reason == "상품 위험 2등급, 안정형 허용 범위(6등급) 밖"
    assert f008.product_name == "가상 누리 코리아성장 증권투자신탁[주식]"
    assert f008.basis == "금융소비자보호법 제17조 제3항"

def test_range_text_for_neutral_customer(product_by_id):
    result = check_suitability("위험중립형", [product_by_id["F-007"]])
    assert result.exclusions[0].reason == "상품 위험 3등급, 위험중립형 허용 범위(4~6등급) 밖"
```

- [ ] **Step 2: 실패 확인** — `pytest tests/rules/test_suitability.py -v` → `ModuleNotFoundError`로 FAIL
- [ ] **Step 3: `rules/suitability.py` 구현.** `MIN_ALLOWED_GRADE` 위에 출처 주석을 단다: 신한투자증권 「투자자성향별 적합금융상품 분류표」(https://ir.shinhaninvest.com/siw/banking-lending/customer-info/investor_tab2/contents.do, 2026-12-20 확인). 금융투자협회 표준투자권유준칙 10-1은 대응표를 회사가 [별표]로 정하게 한다. 실제 데이터의 등급 체계를 확인한 뒤 다시 본다 (설계 12장 1·2번).
- [ ] **Step 4: 통과 확인** — `pytest tests/rules/test_suitability.py -v` → 10 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 위험 성향 대 위험등급 적합성 검사 (금소법 제17조 제3항)"`

---

### Task 3: 사실 검증 1 — 인용과 숫자 대조

**Files:**
- Create: `rules/fact_check.py`
- Test: `tests/rules/test_fact_check_sentence.py`

**Interfaces:**
- Consumes: `Product` (Task 1)
- Produces:
  - `MIN_QUOTE_LEN = 10` (공백 정리 후 글자 수. 짧은 인용은 아무 상품에나 들어 있어서 근거가 못 된다)
  - `extract_numbers(text: str) -> list[str]`: 나온 순서대로. 쉼표를 빼고 소수 끝의 0을 정리한 문자열 (`"3,000만 원"` → `"3000"`, `"0.30%"` → `"0.3"`)
  - `check_quote(quote: str, description: str) -> str | None`: 공백(줄바꿈 포함)을 한 칸으로 정리한 뒤 부분 문자열인지 본다. 통과면 `None`, 아니면 `"인용이 너무 짧음"` 또는 `"인용이 상품 정보에 없음"`
  - `check_numbers(text: str, product: Product, allowed_numbers: set[str]) -> str | None`: `text`에서 상품 이름을 지운 뒤, 숫자마다 상품 설명의 숫자이거나 `allowed_numbers`에 있어야 한다. 처음 어긋난 숫자로 `f"숫자가 상품 정보와 다름: {숫자}"`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_extract_numbers_normalizes():
    assert set(extract_numbers("총보수 연 0.30%, 3,000만 원, 90일")) == {"0.3", "3000", "90"}

def test_quote_exact_and_whitespace_insensitive(product_by_id):
    desc = product_by_id["F-003"].description
    assert check_quote("총보수는 연 0.30%이며", desc) is None
    assert check_quote("총보수는  연\n0.30%이며", desc) is None

def test_quote_missing_or_too_short(product_by_id):
    desc = product_by_id["F-003"].description
    assert check_quote("총보수는 연 0.25%이며", desc) == "인용이 상품 정보에 없음"
    assert check_quote("총보수는", desc) == "인용이 너무 짧음"

def test_numbers_match_or_mismatch(product_by_id):
    f003 = product_by_id["F-003"]
    assert check_numbers("총보수가 연 0.30%로 낮습니다.", f003, set()) is None
    assert check_numbers("총보수가 연 0.25%로 낮습니다.", f003, set()) == "숫자가 상품 정보와 다름: 0.25"

def test_customer_numbers_are_allowed(product_by_id):
    f003 = product_by_id["F-003"]
    assert check_numbers("고객님의 투자 기간 3년에 맞습니다.", f003, {"3"}) is None
    assert check_numbers("고객님의 투자 기간 3년에 맞습니다.", f003, set()) == "숫자가 상품 정보와 다름: 3"

def test_digits_in_product_name_are_ignored():
    p = Product(product_id="X", category="증권", product_type="채권형", product_name="가상 테스트 1호 펀드",
                company="X", risk_grade=5, description="국내 채권에 투자한다. 총보수는 연 0.5%이다.")
    assert check_numbers("가상 테스트 1호 펀드는 총보수가 연 0.5%입니다.", p, set()) is None
```

- [ ] **Step 2: 실패 확인** — `pytest tests/rules/test_fact_check_sentence.py -v` → FAIL
- [ ] **Step 3: 구현.** 숫자 정규식은 `\d+(?:,\d{3})*(?:\.\d+)?`, 정리는 `Decimal`의 `normalize()` 후 `format(..., "f")`
- [ ] **Step 4: 통과 확인** — 같은 명령 → 6 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 사실 검증의 인용 대조와 숫자 대조"`

---

### Task 4: 사실 검증 2 — 금지 표현과 추천 단위 판정

**Files:**
- Modify: `rules/fact_check.py`
- Test: `tests/rules/test_fact_check.py`

**Interfaces:**
- Consumes: Task 3의 `check_quote`, `check_numbers`; `Recommendation`, `Reason`, `RemovedSentence`, `DroppedRecommendation`, `Product` (Task 1)
- Produces:
  - `FACT_CHECK_BASIS = "금융소비자보호법 제19조 제3항"`
  - `find_banned(text: str, product: Product) -> str | None`: 걸린 금지 표현의 이름. 이름은 `"원금 보장"`, `"수익 보장"`, `"확정 수익"`, `"손실 없음"`, `"무조건"`, `"반드시 수익"`, `"절대 안전"`. `원금 보장`과 `수익 보장`은 `보장` 뒤 6글자 안에 `않`, `없`, `안 되`가 있으면(부정형 위험 고지) 걸지 않는다. 조사와 띄어쓰기가 달라도 잡는다(`원금이 보장`, `수익률이 확정`). `product.principal_protected`가 `True`면 `"원금 보장"`은 걸지 않는다.
  - `has_hanja(text: str, product: Product) -> bool`: `text`에서 `product.product_name`을 지운 뒤 한자(유니코드 U+3400~U+4DBF, U+4E00~U+9FFF, U+F900~U+FAFF)가 남으면 `True`. 모델이 중국어를 섞는 경우를 막는다(설계 5장, 작성자 결정 2026-12-21).
  - `FactCheckResult(kept: list[Recommendation], removed_sentences: list[RemovedSentence], dropped: list[DroppedRecommendation])` (pydantic)
  - `fact_check(recommendations: list[Recommendation], products: list[Product], allowed_numbers: set[str]) -> FactCheckResult`: `products`에 없는 ID는 `"후보에 없는 상품"`으로 뺀다. 이유 문장마다 인용 → 숫자 → 금지 표현(`text`만) → 한자(`text`만) 순으로 보고, 처음 걸린 사유로 그 문장을 지운다(금지 표현은 `f"금지 표현: {이름}"`, 한자는 `"한자 섞임"`). 남은 문장이 없는 추천은 `"남은 근거 문장 없음"`으로 뺀다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
@pytest.mark.parametrize("text", [
    "원금 보장 상품이라 안심하셔도 됩니다.", "원금이 보장되어 안전합니다.", "수익이 보장됩니다.",
    "확정 수익을 받을 수 있습니다.", "수익률이 확정되어 있습니다.", "손실이 없습니다.",
    "무조건 오르는 상품입니다.", "반드시 수익이 납니다.", "절대 안전한 상품입니다."])
def test_banned_detected(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is not None

@pytest.mark.parametrize("text", [
    "원금이 보장되지 않는 상품입니다.", "원금 보장이 되지 않으므로 손실이 날 수 있습니다.",
    "수익이 보장되지 않습니다.", "예금자보호법에 따라 보호되지 않습니다."])
def test_negated_disclosure_is_kept(text, product_by_id):
    assert find_banned(text, product_by_id["F-002"]) is None

def test_principal_protected_product_may_say_so(product_by_id):
    p = product_by_id["F-002"].model_copy(update={"principal_protected": True})
    assert find_banned("원금이 보장됩니다.", p) is None

def test_hanja_detected_but_product_name_allowed(product_by_id):
    p = product_by_id["F-002"]
    assert has_hanja("이 상품은 安定적인 수익을 노립니다.", p) is True
    assert has_hanja("단기 국채에 투자합니다.", p) is False
    named = p.model_copy(update={"product_name": "가상 韓國 채권 펀드"})
    assert has_hanja("가상 韓國 채권 펀드는 단기 국채에 투자합니다.", named) is False

def test_hanja_sentence_is_removed(products):
    good = Reason(text="총보수가 연 0.15%로 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")
    mixed = Reason(text="언제든 換매할 수 있습니다.", quote="언제든 환매할 수 있다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[good, mixed])], products, set())
    assert result.kept == [Recommendation(product_id="F-001", reasons=[good])]
    assert result.removed_sentences == [RemovedSentence(
        product_id="F-001", text="언제든 換매할 수 있습니다.", reason="한자 섞임")]

def test_removes_failing_sentence_and_keeps_rest(products):
    good = Reason(text="총보수가 연 0.15%로 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")
    bad = Reason(text="원금이 보장되어 안전합니다.", quote="언제든 환매할 수 있다")
    result = fact_check([Recommendation(product_id="F-001", reasons=[good, bad])], products, set())
    assert result.kept == [Recommendation(product_id="F-001", reasons=[good])]
    assert result.removed_sentences == [RemovedSentence(
        product_id="F-001", text="원금이 보장되어 안전합니다.", reason="금지 표현: 원금 보장")]

def test_unknown_product_is_dropped(products):
    rec = Recommendation(product_id="F-999", reasons=[Reason(text="좋습니다.", quote="언제든 환매할 수 있다")])
    result = fact_check([rec], products, set())
    assert result.kept == []
    assert result.dropped == [DroppedRecommendation(product_id="F-999", reason="후보에 없는 상품")]

def test_recommendation_without_remaining_sentence_is_dropped(products):
    rec = Recommendation(product_id="F-002", reasons=[
        Reason(text="원금 보장 상품입니다.", quote="원금이 100% 보장되는 상품이다")])
    result = fact_check([rec], products, set())
    assert result.removed_sentences[0].reason == "인용이 상품 정보에 없음"
    assert result.dropped == [DroppedRecommendation(product_id="F-002", reason="남은 근거 문장 없음")]
```

- [ ] **Step 2: 실패 확인** — `pytest tests/rules/test_fact_check.py -v` → FAIL
- [ ] **Step 3: 구현.** 금지 표현 목록 위에 출처 주석: 금소법 제19조 제3항 "불확실한 사항에 대하여 단정적 판단을 제공하거나 확실하다고 오인하게 할 소지가 있는 내용"
- [ ] **Step 4: 통과 확인** — `pytest tests/rules -v` → 모두 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 사실 검증의 금지 표현 검사와 추천 단위 판정 (금소법 제19조 제3항)"`

---

### Task 5: LLM 연결

**Files:**
- Create: `agents/llm.py`
- Test: `tests/agents/test_llm.py`

**Interfaces:**
- Produces:
  - `class LLMOutputError(Exception)`
  - `class LLM(Protocol)`: `chat_json(self, system: str, user: str, schema: type[T]) -> T` (`T`는 `BaseModel` 하위형)
  - `class FakeLLM`: `__init__(self, responses: list[BaseModel | dict | str])`, 속성 `calls: list[dict]`(호출마다 `{"system", "user", "schema"}`). 응답을 순서대로 `schema`로 검증해 돌려준다(`dict`는 `model_validate`, `str`은 `model_validate_json`, 실패하면 `LLMOutputError`). 응답이 바닥나면 `AssertionError`.
  - `class OllamaLLM`: `__init__(self, model: str | None = None, host: str | None = None, temperature: float = 0.0, client=None)`. 속성 `model: str`. `model` 인자가 없으면 `OLLAMA_MODEL`, 그것도 없으면 `"qwen3.5:9b"`. 생성만으로는 서버에 접속하지 않는다. `client`가 없으면 `ollama.Client(host=host)`. `chat_json`은 `client.chat(model=..., messages=[{"role": "system", ...}, {"role": "user", ...}], format=schema.model_json_schema(), think=False, options={"temperature": temperature})`를 부르고 `response.message.content`를 검증한다. 검증 실패 시 한 번 더 부르고, 또 실패하면 `LLMOutputError`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
class Demo(BaseModel):
    name: str
    n: int

class StubClient:
    def __init__(self, contents):
        self.contents, self.calls = list(contents), []
    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self.contents.pop(0)))

def test_fake_llm_returns_in_order_and_records_calls():
    llm = FakeLLM([{"name": "a", "n": 1}, Demo(name="b", n=2)])
    assert llm.chat_json("s", "u1", Demo) == Demo(name="a", n=1)
    assert llm.chat_json("s", "u2", Demo).name == "b"
    assert [c["user"] for c in llm.calls] == ["u1", "u2"]

def test_fake_llm_invalid_output_raises():
    with pytest.raises(LLMOutputError):
        FakeLLM(["not json"]).chat_json("s", "u", Demo)

def test_ollama_llm_retries_once_then_succeeds():
    stub = StubClient(['{"name": 1}', '{"name": "a", "n": 1}'])
    assert OllamaLLM(model="m", client=stub).chat_json("s", "u", Demo) == Demo(name="a", n=1)
    assert len(stub.calls) == 2
    assert stub.calls[0]["format"] == Demo.model_json_schema()
    assert stub.calls[0]["options"]["temperature"] == 0.0
    assert stub.calls[0]["think"] is False

def test_ollama_llm_raises_after_two_bad_outputs():
    with pytest.raises(LLMOutputError):
        OllamaLLM(model="m", client=StubClient(["x", "y"])).chat_json("s", "u", Demo)

def test_default_model(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert OllamaLLM(client=StubClient([])).model == "qwen3.5:9b"
    monkeypatch.setenv("OLLAMA_MODEL", "other")
    assert OllamaLLM(client=StubClient([])).model == "other"
```

- [ ] **Step 2: 실패 확인** — `pytest tests/agents/test_llm.py -v` → FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — 같은 명령 → 5 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: LLM 인터페이스와 테스트용 FakeLLM, Ollama 연결"`

---

### Task 6: 조건 추출 에이전트

**Files:**
- Create: `agents/extractor.py`
- Test: `tests/agents/test_extractor.py`

**Interfaces:**
- Consumes: `LLM` (Task 5), `Conditions` (Task 1), `extract_numbers` (Task 3)
- Produces:
  - `EXTRACT_SYSTEM_PROMPT: str`: 질문에서 투자 목적, 투자 기간(개월 수 정수, 3년 → 36), 금액(원 단위 정수, 3천만 원 → 30000000)만 뽑는다. 질문에 없으면 `null`이고 추측하지 않는다. 위험 성향은 뽑지 않는다.
  - `extract_conditions(question: str, llm: LLM) -> Conditions`: `llm.chat_json(EXTRACT_SYSTEM_PROMPT, <질문이 든 user 문장>, Conditions)`
  - `needs_more_info(conditions: Conditions) -> bool`: 세 값이 모두 `None`일 때만 `True` (판단: 하나라도 있으면 추천한다. 실제 데이터에서 보류가 너무 많아지지 않게)
  - `FOLLOW_UP_MESSAGE = "추천을 위해 투자 목적, 투자 기간, 투자 금액 중 아시는 것을 알려 주세요."`
  - `condition_numbers(question: str, conditions: Conditions) -> set[str]`: 질문의 숫자, `period_months`, 12로 나누어떨어지면 연 단위 값, `amount_won`, 1만으로 나누어떨어지면 만 원 단위 값

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_extract_conditions_sends_question_and_returns_conditions():
    llm = FakeLLM([{"purpose": "노후 자금", "period_months": 36, "amount_won": 30000000}])
    result = extract_conditions("퇴직금 3천만 원을 3년 굴리고 싶어요", llm)
    assert result == Conditions(purpose="노후 자금", period_months=36, amount_won=30000000)
    assert "퇴직금 3천만 원을 3년 굴리고 싶어요" in llm.calls[0]["user"]
    assert llm.calls[0]["system"] == EXTRACT_SYSTEM_PROMPT
    assert llm.calls[0]["schema"] is Conditions

def test_needs_more_info_only_when_all_missing():
    assert needs_more_info(Conditions())
    assert not needs_more_info(Conditions(period_months=12))

def test_condition_numbers():
    numbers = condition_numbers("3천만 원을 3년", Conditions(period_months=36, amount_won=30000000))
    assert numbers == {"3", "36", "30000000", "3000"}
```

- [ ] **Step 2: 실패 확인** — `pytest tests/agents/test_extractor.py -v` → FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — 같은 명령 → 3 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 질문에서 목적, 기간, 금액을 뽑는 조건 추출 에이전트"`

---

### Task 7: 추천 에이전트

**Files:**
- Create: `agents/recommender.py`
- Test: `tests/agents/test_recommender.py`

**Interfaces:**
- Consumes: `LLM` (Task 5), `Customer`, `Conditions`, `Product`, `Recommendation` (Task 1)
- Produces:
  - `RECOMMEND_SYSTEM_PROMPT: str`: 주어진 후보 중에서만 고른다. 후보가 2개 이상이면 2~4개, 1개면 그 1개를 고른다. 이유 문장마다 그 상품 설명에서 그대로 베낀 `quote`를 붙인다. 원금 보장, 확정 수익 같은 단정 표현을 쓰지 않는다. 숫자는 설명에 적힌 그대로 쓴다.
  - `class RecommenderOutput(BaseModel)`: `recommendations: list[Recommendation]`
  - `MAX_RECOMMENDATIONS = 4`
  - `build_recommend_prompt(customer: Customer, question: str, conditions: Conditions | None, products: list[Product]) -> str`: 고객의 나이, 직업, 위험 성향, 질문, 조건(`None`인 값은 `"언급 없음"`, `conditions`가 `None`이면 조건 줄 없음)과 상품마다 ID, 이름, 위험등급(없으면 `"해당 없음"`), 설명. `conditions=None`은 2/3 계획서의 기준선 A가 쓴다.
  - `recommend(customer: Customer, question: str, conditions: Conditions | None, products: list[Product], llm: LLM) -> list[Recommendation]`: `products`가 비면 LLM을 부르지 않고 `[]`. 같은 상품 ID는 처음 것만 남기고, 앞에서부터 `MAX_RECOMMENDATIONS`개.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def rec(pid):
    return {"product_id": pid, "reasons": [{"text": "좋습니다.", "quote": "언제든 환매할 수 있다"}]}

def test_prompt_lists_only_given_products(customer_by_id, product_by_id):
    prompt = build_recommend_prompt(customer_by_id["C-A"], "안전하게 굴리고 싶어요",
                                    Conditions(period_months=36),
                                    [product_by_id["F-001"], product_by_id["F-002"]])
    assert "F-001" in prompt and product_by_id["F-001"].description in prompt
    assert "F-008" not in prompt
    assert "안정형" in prompt and "언급 없음" in prompt

def test_prompt_without_conditions(customer_by_id, product_by_id):
    prompt = build_recommend_prompt(customer_by_id["C-A"], "질문", None, [product_by_id["F-012"]])
    assert "해당 없음" in prompt and "언급 없음" not in prompt

def test_recommend_dedupes_and_caps_at_four(customer_by_id, products):
    llm = FakeLLM([{"recommendations": [rec(p) for p in ["F-001", "F-001", "F-002", "F-003", "F-004", "F-005"]]}])
    result = recommend(customer_by_id["C-C"], "질문", Conditions(), products, llm)
    assert [r.product_id for r in result] == ["F-001", "F-002", "F-003", "F-004"]
    assert llm.calls[0]["system"] == RECOMMEND_SYSTEM_PROMPT
    assert llm.calls[0]["schema"] is RecommenderOutput

def test_recommend_without_products_skips_llm(customer_by_id):
    llm = FakeLLM([])
    assert recommend(customer_by_id["C-A"], "질문", Conditions(), [], llm) == []
    assert llm.calls == []
```

- [ ] **Step 2: 실패 확인** — `pytest tests/agents/test_recommender.py -v` → FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — 같은 명령 → 4 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 적합성 통과 후보만 보고 인용을 붙여 추천하는 추천 에이전트"`

---

### Task 8: 판단 기록

**Files:**
- Create: `app/decision_log.py`
- Test: `tests/app/test_decision_log.py`

**Interfaces:**
- Produces:
  - 단계 이름 상수: `STEP_RISK = "위험 성향 확인"`, `STEP_EXTRACT = "조건 추출"`, `STEP_SUITABILITY = "적합성 검사"`, `STEP_RECOMMEND = "추천 선택"`, `STEP_FACT = "사실 검증"`, `STEP_APPROVAL = "고객 승인"`
  - `LogEntry(step: str, result: str, basis: str | None = None, detail: dict = {})` (pydantic)
  - `DecisionLog` (pydantic): `consultation_id: str`(기본 `uuid4().hex`), `created_at: str`(기본 현재 시각 ISO 8601, 시간대 포함), `customer_id: str`, `question: str`, `entries: list[LogEntry] = []`, `approval: Literal["대기", "승인", "거절"] | None = None`
    - `add(self, step: str, result: str, basis: str | None = None, detail: dict | None = None) -> None`
    - `record_approval(self, approved: bool) -> None`: `approval`을 `"승인"`/`"거절"`로 바꾸고 `STEP_APPROVAL` 항목을 같은 결과로 추가
    - `save(self, directory: Path | None = None) -> Path`: 기본 폴더는 `DECISION_LOG_DIR` 또는 `logs/decisions`. 폴더가 없으면 만든다. 파일 이름 `{consultation_id}.json`, UTF-8, `ensure_ascii=False`
  - `load_log(path: Path) -> DecisionLog`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_save_and_load_roundtrip_keeps_korean(tmp_path):
    log = DecisionLog(customer_id="C-A", question="질문")
    log.add(STEP_SUITABILITY, "차단 1건", basis="금융소비자보호법 제17조 제3항", detail={"excluded": ["F-008"]})
    path = log.save(tmp_path)
    assert path == tmp_path / f"{log.consultation_id}.json"
    assert "적합성 검사" in path.read_text(encoding="utf-8")
    assert load_log(path) == log

def test_record_approval_appends_entry():
    log = DecisionLog(customer_id="C-A", question="질문", approval="대기")
    log.record_approval(True)
    assert log.approval == "승인"
    assert (log.entries[-1].step, log.entries[-1].result) == ("고객 승인", "승인")

def test_default_directory_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path / "d"))
    assert DecisionLog(customer_id="C-A", question="q").save().parent == tmp_path / "d"
```

- [ ] **Step 2: 실패 확인** — `pytest tests/app -v` → FAIL
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** — 같은 명령 → 3 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 단계별 판단 근거를 JSON으로 남기는 판단 기록"`

---

### Task 9: 흐름 연결 (LangGraph)

**Files:**
- Create: `agents/flow.py`
- Test: `tests/agents/test_flow.py`

**Interfaces:**
- Consumes: Task 1~8의 모든 Produces
- Produces:
  - 안내 문구: `DIAGNOSIS_MESSAGE = "투자성향 진단 결과가 없어 추천할 수 없습니다. 먼저 투자성향 진단을 받아 주세요."`, `NO_SUITABLE_MESSAGE = "고객님의 투자성향에 맞는 후보 상품이 없습니다."`, `NO_GROUNDED_MESSAGE = "근거를 확인할 수 있는 추천이 없습니다. 상담 직원에게 문의해 주세요."`, `ERROR_MESSAGE = "AI 응답을 해석하지 못했습니다. 다시 시도해 주세요."` (추가 질문은 Task 6의 `FOLLOW_UP_MESSAGE`)
  - `build_graph(llm: LLM)`: 컴파일된 LangGraph `StateGraph`
  - `consult(customer: Customer, question: str, candidates: list[Product], llm: LLM) -> ConsultResult`: 기록은 `result.log`(`DecisionLog.model_dump()`)에 담아 돌려주고, 파일로 저장하지 않는다.
- 노드와 분기 (설계 5장 처리 흐름):
  1. 위험 성향 확인: `risk_type`이 없으면 `"진단 요청"`으로 끝 (LLM 호출 없음)
  2. 조건 추출: `needs_more_info`면 `"추가 질문"`으로 끝
  3. 적합성 검사: 남은 후보가 없으면 `"추천 없음"` + `NO_SUITABLE_MESSAGE`로 끝
  4. 추천 선택: 남은 후보만 넘긴다
  5. 사실 검증: `allowed_numbers = condition_numbers(question, conditions)`, 후보는 적합성 통과 상품. 남은 추천이 있으면 `"추천"`(기록의 `approval = "대기"`), 없으면 `"추천 없음"` + `NO_GROUNDED_MESSAGE`
  - 2나 4에서 `LLMOutputError`가 나면 `"오류"` + `ERROR_MESSAGE`로 끝
  - 단계마다 그 단계 이름으로 기록을 한 줄 남긴다. 적합성 검사의 `basis`는 `SUITABILITY_BASIS`, 사실 검증의 `basis`는 `FACT_CHECK_BASIS`
  - 기록의 `detail` (설계 5장 「판단 기록」): 위험 성향 확인 `{"risk_type"}`, 조건 추출 `{"conditions"}`, 적합성 검사 `{"allowed": [상품 ID], "exclusions": [Exclusion]}`, 추천 선택 `{"recommended": [상품 ID]}`, 사실 검증 `{"kept": [Recommendation], "removed_sentences": [...], "dropped": [...]}`. 값은 모두 `model_dump()`한 것

- [ ] **Step 1: 실패하는 테스트 작성**

```python
A_QUESTION = "퇴직금 중 3천만 원을 3년 정도 안전하게 굴리고 싶어요."
A_CONDITIONS = {"purpose": "노후 자금 운용", "period_months": 36, "amount_won": 30000000}
GOOD = {"text": "총보수가 연 0.15%로 낮고 3년 동안 운용하기 좋습니다.", "quote": "총보수는 연 0.15%이며 환매수수료는 없다"}
BANNED = {"text": "원금이 보장되어 안전합니다.", "quote": "언제든 환매할 수 있다"}
F002 = {"text": "만기가 짧은 국채에 투자합니다.", "quote": "잔존 만기 1년 이내의 국채와 통안채에 투자한다"}

def test_normal_recommendation_for_stable_customer(customer_by_id, products):
    llm = FakeLLM([A_CONDITIONS, {"recommendations": [
        {"product_id": "F-001", "reasons": [GOOD, BANNED]},
        {"product_id": "F-002", "reasons": [F002]}]}])
    result = consult(customer_by_id["C-A"], A_QUESTION, products, llm)
    assert result.status == "추천"
    assert [r.product_id for r in result.recommendations] == ["F-001", "F-002"]
    assert len(result.recommendations[0].reasons) == 1
    assert result.removed_sentences[0].reason == "금지 표현: 원금 보장"
    assert len(result.exclusions) == 9
    assert "F-008" not in llm.calls[1]["user"]
    assert [e["step"] for e in result.log["entries"]] == [
        "위험 성향 확인", "조건 추출", "적합성 검사", "추천 선택", "사실 검증"]
    assert result.log["approval"] == "대기"
    suitability_entry = result.log["entries"][2]
    assert suitability_entry["basis"] == "금융소비자보호법 제17조 제3항"
    assert len(suitability_entry["detail"]["exclusions"]) == 9
    assert result.log["entries"][4]["detail"]["removed_sentences"][0]["text"] == "원금이 보장되어 안전합니다."

def test_missing_risk_type_asks_for_diagnosis(customer_by_id, products):
    llm = FakeLLM([])
    result = consult(customer_by_id["C-D"], "매달 30만 원씩 넣을 상품?", products, llm)
    assert (result.status, result.message) == ("진단 요청", DIAGNOSIS_MESSAGE)
    assert llm.calls == []

def test_no_conditions_asks_follow_up(customer_by_id, products):
    llm = FakeLLM([{}])
    result = consult(customer_by_id["C-C"], "괜찮은 펀드 하나 추천해 주세요.", products, llm)
    assert (result.status, result.message) == ("추가 질문", FOLLOW_UP_MESSAGE)
    assert len(llm.calls) == 1

def test_all_candidates_unsuitable_skips_recommender(customer_by_id, product_by_id):
    llm = FakeLLM([A_CONDITIONS])
    result = consult(customer_by_id["C-A"], A_QUESTION, [product_by_id["F-008"], product_by_id["F-010"]], llm)
    assert (result.status, result.message) == ("추천 없음", NO_SUITABLE_MESSAGE)
    assert len(llm.calls) == 1

def test_invented_or_excluded_products_never_reach_the_customer(customer_by_id, products):
    # F-999는 지어낸 상품, F-008은 적합성 검사에서 빠진 상품이다
    llm = FakeLLM([A_CONDITIONS, {"recommendations": [
        {"product_id": "F-999", "reasons": [GOOD]}, {"product_id": "F-008", "reasons": [GOOD]}]}])
    result = consult(customer_by_id["C-A"], A_QUESTION, products, llm)
    assert (result.status, result.message) == ("추천 없음", NO_GROUNDED_MESSAGE)
    assert result.recommendations == []
    assert [(d.product_id, d.reason) for d in result.dropped] == [
        ("F-999", "후보에 없는 상품"), ("F-008", "후보에 없는 상품")]

def test_unreadable_llm_output_ends_with_error(customer_by_id, products):
    result = consult(customer_by_id["C-A"], A_QUESTION, products, FakeLLM(["not json"]))
    assert (result.status, result.message) == ("오류", ERROR_MESSAGE)
```

- [ ] **Step 2: 실패 확인** — `pytest tests/agents/test_flow.py -v` → FAIL
- [ ] **Step 3: 구현.** 상태는 `TypedDict`, 분기는 `add_conditional_edges`
- [ ] **Step 4: 통과 확인** — `pytest -v` → 모두 passed (ollama 표시 테스트는 skipped)
- [ ] **Step 5: 커밋** — `git commit -m "feat: LangGraph로 추출, 적합성, 추천, 사실 검증, 기록을 잇는 추천 흐름"`

---

### Task 10: 한 번 돌려 보는 명령과 실제 Ollama 확인

**Files:**
- Create: `agents/run.py`, `tests/agents/test_run.py`, `tests/test_ollama_smoke.py`
- Modify: `CLAUDE.md` (「명령」 절)

**Interfaces:**
- Consumes: `consult`(Task 9), `OllamaLLM`(Task 5), `load_products`, `get_customer`(Task 1), `DecisionLog`(Task 8)
- Produces:
  - `format_result(result: ConsultResult, products: list[Product]) -> str`: 상태와 안내 문구, 제외 `"⛔ 제외: {상품명} ({사유})"`, 추천 `"추천: {상품명}"`, 이유 `"  - {문장}"`과 `"    근거: \"{인용}\""`, 지운 문장 `"✂ 지운 문장: {문장} ({사유})"`, 뺀 추천 `"✂ 뺀 추천: {상품 ID} ({사유})"`
  - `main(argv: list[str] | None = None) -> int`: `python -m agents.run --customer C-A --question "..."` 또는 `--demo`(그 고객의 `demo_questions`를 차례로). 후보는 `fixtures/products.json` 전체, LLM은 `OllamaLLM()`. 결과를 출력하고 기록을 `DecisionLog.model_validate(result.log).save()`로 저장한다. 성공 시 `0`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_format_result_shows_every_part(products):
    result = ConsultResult(
        status="추천", customer_id="C-A", question="q",
        exclusions=[Exclusion(product_id="F-008", product_name="가상 누리 코리아성장 증권투자신탁[주식]",
                              reason="상품 위험 2등급, 안정형 허용 범위(6등급) 밖", basis="금융소비자보호법 제17조 제3항")],
        recommendations=[Recommendation(product_id="F-001", reasons=[
            Reason(text="총보수가 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")])],
        removed_sentences=[RemovedSentence(product_id="F-001", text="원금이 보장되어 안전합니다.", reason="금지 표현: 원금 보장")])
    text = format_result(result, products)
    assert "⛔ 제외: 가상 누리 코리아성장 증권투자신탁[주식] (상품 위험 2등급, 안정형 허용 범위(6등급) 밖)" in text
    assert "추천: 가상 한빛 개인 MMF" in text
    assert '근거: "총보수는 연 0.15%이며 환매수수료는 없다"' in text
    assert "✂ 지운 문장: 원금이 보장되어 안전합니다. (금지 표현: 원금 보장)" in text

def test_main_saves_decision_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    assert main(["--customer", "C-D", "--question", "추천해 주세요"]) == 0
    assert DIAGNOSIS_MESSAGE in capsys.readouterr().out
    assert len(list(tmp_path.glob("*.json"))) == 1
```

`tests/test_ollama_smoke.py` (`@pytest.mark.ollama`): 고객 A의 첫 시연 질문으로 `consult(..., OllamaLLM())`를 돌려 `status`가 `"추천"` 또는 `"추천 없음"`이고, 추천된 상품 ID가 모두 `{"F-001", "F-002", "F-012"}` 안에 있음을 확인한다.

- [ ] **Step 2: 실패 확인** — `pytest tests/agents/test_run.py -v` → FAIL
- [ ] **Step 3: `agents/run.py` 구현 (`argparse`)**
- [ ] **Step 4: 통과 확인** — `pytest -v` → 모두 passed, ollama 1 skipped
- [ ] **Step 5: `CLAUDE.md` 「명령」 절을 실제 명령으로 바꾼다**

```bash
pip install -e ".[dev]"                              # 설치
pytest                                               # 전체 테스트 (실제 Ollama 테스트는 건너뜀)
pytest tests/rules/test_suitability.py -v            # 파일 하나
RUN_OLLAMA_TESTS=1 pytest -m ollama -v               # 실제 Ollama 확인 (작성자 PC)
python -m agents.run --customer C-A --demo           # 가상 고객 A의 시연 질문 돌려 보기 (작성자 PC)
python tools/inspect_schema.py <데이터 폴더>          # 데이터 구조만 출력 (작성자 PC)
```

「구조」 절의 "계획된 폴더" 줄은 실제 폴더(`core/`, `rules/`, `agents/`, `app/`)로 고친다.

- [ ] **Step 6: 커밋** — `git commit -m "feat: 가상 고객으로 추천 흐름을 돌려 보는 명령과 Ollama 확인 테스트"`

---

## 다음 계획서

이 계획서가 끝나고 작성자 PC 작업 결과가 오면 쓴다.

- **2/3 평가 (`eval/`):** 실제 데이터 불러오기(`inspect_schema` 출력에 맞춰 라벨, 상품, 소비자 연결), 평가셋 고정(개발용 약 200, 테스트 약 300, 시드와 목록 파일), 기준선 A(같은 로컬 모델, 모든 후보, `build_recommend_prompt(..., conditions=None, ...)` 재사용), 기준선 B(PC 확인 결과에 맞춘 연결), 지표(F1 두 가지, 위반률, 자동 틀린 설명률, 근거 연결률, 보류율, 치우침, 집중도, 처리 시간), 사람 판정 150건 시트 내보내기, 실행 기록 표.
- **3/3 상담 화면 (`app/`):** FastAPI 서버, Gradio 상담 화면(고객 정보, 대화, 판단 기록 칸), 근거 확인과 고객 승인 버튼(`record_approval`), 가입 신청서 초안 단계.
