# 후보 검색(RAG) 구현 계획서

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 상품 수천 개가 들어와도 적합성 검사를 통과한 상품 중에서 고객 질문과 가까운 10개만 골라 추천 단계에 넘기는 검색을 만들고, 검색이 정답 상품을 얼마나 포함하는지 재는 명령을 만든다.

**Architecture:** 상품 설명을 문장 벡터로 바꿔 파일 하나(색인)에 저장하고, 질문 벡터와의 코사인 유사도로 순위를 매긴다. 벡터는 `Embedder` 인터페이스로만 만든다. 테스트는 `FakeEmbedder`, 실제 실행은 Ollama의 임베딩 모델을 쓴다. `consult()`는 `retriever`를 받았을 때만 검색 단계를 거치고, 안 받으면 지금과 똑같이 동작한다.

**Tech Stack:** Python 3.11 이상, pydantic 2, LangGraph 1.x, ollama(파이썬 클라이언트) 0.6 이상, numpy, pytest

**Spec:** `docs/specs/2026-12-21-finetune-rag-plan.md` 2장, `docs/specs/2026-12-18-finance-recommendation-design.md` 5장(후보 검색)·6장(RAG 지표)·8장(데이터 보호)

**계획서 나누기:** 이 계획서는 RAG만 다룬다. 파인튜닝 계획서는 진행 계획 4장의 확인이 끝난 뒤에 쓴다. 평가(2/3)와 상담 화면(3/3)은 따로 쓴다. Task 6의 `eval/labels.py`는 2/3 계획서가 이어서 쓴다.

**브랜치:** `main`에서 `feat/rag-retrieval`을 만들어 작업한다.

**작업별 모델 (설계 7장):** Task 1~3, 6은 구현 Sonnet, 리뷰 Opus. Task 4는 구현 Sonnet, 리뷰 Sonnet. Task 5는 구현 Haiku, 리뷰 Sonnet. 마지막 전체 리뷰는 Opus.

## Global Constraints

- 새 의존성은 `numpy>=1.26` 하나다. 벡터 DB는 쓰지 않는다(상품 8,000개는 행렬 곱 한 번이면 된다).
- 테스트는 실제 Ollama를 부르지 않는다. 실제 호출 테스트는 `@pytest.mark.ollama`를 달고 `RUN_OLLAMA_TESTS=1`일 때만 돈다.
- 테스트 데이터는 `fixtures/`와 테스트가 `tmp_path`에 만드는 가짜 파일뿐이다. AI Hub 레코드를 저장소에 넣지 않는다 (설계 8장).
- AI Hub 데이터 폴더는 환경 변수 `AIHUB_DATA_DIR`로 받는다. `Training`과 `Validation` 폴더가 바로 아래에 있는 폴더다.
- 색인 파일은 환경 변수 `PRODUCT_INDEX_PATH`로 받고 저장소 밖에 둔다. `.gitignore`에 `*.npz`를 넣는다.
- 실제 데이터를 읽는 명령은 **집계 숫자만** 출력한다. 상품 이름, 질문, 설명을 출력하지 않는다 (설계 8장). `agents.run --catalog`는 작성자가 데스크톱에서 직접 볼 때만 쓴다.
- 임베딩 모델 기본값은 `bge-m3`이고 환경 변수 `OLLAMA_EMBED_MODEL`로 바꾼다. 임베딩은 CPU로 돌린다(`num_gpu: 0`). 8GB GPU에는 추천 모델이 올라가 있어서, 임베딩까지 GPU에 올리면 모델이 서로 밀어낸다.
- 검색으로 넘기는 후보는 10개(`TOP_K = 10`), 화면에 보이는 제외 상품은 5개(`EXCLUSION_TOP_K = 5`)다.
- `retriever` 없이 부른 `consult()`의 결과와 기록은 지금과 한 글자도 다르지 않다. 기존 테스트를 고치지 않는다.
- 사람이 보는 문구는 한국어다. 커밋 메시지는 `feat:`, `fix:`, `docs:`, `refactor:`로 시작한다.
- 전체 테스트는 `.venv/Scripts/python.exe -m pytest -W error`로 돌리고 경고 0이 기준이다.

## Review Focus

- **색인을 만든 뒤 상품이 바뀌었다(색인에 없는 상품이 들어온다):** 그 상품을 조용히 빼지 않고 `SearchError`로 "색인을 다시 만들라"고 알려야 한다. (Task 3)
- **허용 상품이 10개보다 적다:** 오류 없이 전부 후보로 넘어가야 한다. (Task 3, Task 4)
- **상품 수천 개가 적합성에서 빠진다:** 결과와 판단 기록에 제외 상품 수천 건이 통째로 들어가면 안 된다. 기록에는 건수와 등급별 집계, 결과에는 질문과 가까운 5건만 남아야 한다. (Task 4)
- **임베딩 서버가 꺼져 있다:** 상담이 예외로 죽지 않고 상태 `"오류"`와 안내 문구로 끝나야 한다. (Task 2, Task 4)
- **같은 이름의 상품이 둘 있다(실제 증권 8,000개 중 34쌍):** 불러올 때 ID가 겹치지 않아야 하고, 정답 포함률은 이름이 같은 상품 중 하나만 검색돼도 맞힌 것으로 세야 한다. (Task 1, Task 6)

---

## 작성자 확인이 필요한 것 (Task 5 실행 전)

- [ ] 데스크톱에서 `ollama pull bge-m3`(약 1.2GB)를 받아도 되는지. Ollama 공식 저장소에서 받는다.

---

### Task 1: 실제 증권 상품 불러오기

**Files:**
- Create: `core/catalog.py`
- Test: `tests/core/test_catalog.py`

**Interfaces:**
- Consumes: `core.models.Product`
- Produces:
  - `load_aihub_securities(data_dir: Path) -> list[Product]`
  - `aihub_data_dir() -> Path` (`AIHUB_DATA_DIR`가 없으면 `RuntimeError("AIHUB_DATA_DIR 환경 변수가 필요합니다")`)
  - `normalize_name(name: str) -> str` (공백을 모두 지운다. Task 6이 정답 이름을 이을 때 쓴다)

실제 데이터 모양(2026-12-21 집계로 확인): `<data_dir>/Training/01.원천데이터/` 아래 하위 폴더들에 상품마다 JSON 파일이 하나씩 있다. 파일은 BOM이 붙은 UTF-8일 수 있어 `utf-8-sig`로 읽는다. 증권 파일에는 `risk_grade`가 있고 보험 파일에는 없다. 증권 8,000개는 `investment_strategy`가 모두 채워져 있고, `risk_grade`는 `"2등급(높은위험)"` 같은 글이다. `protected_type`은 모두 `"원금 비보장형"`이다. 파일 이름(확장자 제외)은 8,000개가 서로 다르고, 상품 이름은 34쌍이 겹친다.

필드 대응:

| `Product` | 원천 |
| --- | --- |
| `product_id` | `"S-" + sha1(파일 이름(확장자 제외)의 UTF-8).hexdigest()[:10]` |
| `category` | `"증권"` |
| `product_type` | `product_type` |
| `product_name` | `product_name` (앞뒤 공백 제거) |
| `company` | `""` (증권 원천에는 회사 필드가 없다) |
| `risk_grade` | `risk_grade`에서 처음 나오는 1~6 숫자. 없으면 `None` |
| `risk_label` | `risk_grade` 원문 |
| `principal_protected` | `protected_type == "원금 보장형"` |
| `description` | `investment_strategy` |

- [ ] **Step 1: 실패하는 테스트 쓰기** (`tests/core/test_catalog.py`)

```python
import json

import pytest

from core.catalog import aihub_data_dir, load_aihub_securities, normalize_name


def write(root, folder, stem, record, bom=True):
    d = root / "Training" / "01.원천데이터" / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps(record, ensure_ascii=False),
                                    encoding="utf-8-sig" if bom else "utf-8")


SEC = {"product_name": " 가짜 채권 펀드 ", "product_type": "채권형", "risk_grade": "5등급(낮은위험)",
       "protected_type": "원금 비보장형", "investment_strategy": "국공채에 70% 이상 투자한다."}


def test_loads_securities_and_skips_insurance(tmp_path):
    write(tmp_path, "TS_1.상품_1.증권_02.채권형", "증권_02_가짜 채권 펀드", SEC)
    write(tmp_path, "TS_1.상품_2.보험_01.연금", "보험_01_가짜 연금", {"product_name": "가짜 연금", "product_type": "연금", "company": "가짜생명"}, bom=False)
    [p] = load_aihub_securities(tmp_path)
    assert (p.category, p.product_type, p.product_name, p.company) == ("증권", "채권형", "가짜 채권 펀드", "")
    assert (p.risk_grade, p.risk_label, p.principal_protected) == (5, "5등급(낮은위험)", False)
    assert p.description == "국공채에 70% 이상 투자한다."
    assert p.product_id.startswith("S-") and len(p.product_id) == 12


def test_same_name_in_two_files_gets_two_ids_in_stable_order(tmp_path):
    write(tmp_path, "a", "증권_01_같은 이름(A)", SEC)
    write(tmp_path, "b", "증권_01_같은 이름(C)", SEC)
    first, second = load_aihub_securities(tmp_path), load_aihub_securities(tmp_path)
    assert len({p.product_id for p in first}) == 2
    assert [p.product_id for p in first] == [p.product_id for p in second] == sorted(p.product_id for p in first)


def test_unreadable_grade_becomes_none(tmp_path):
    write(tmp_path, "a", "증권_01_등급 없음", {**SEC, "risk_grade": "-"})
    assert load_aihub_securities(tmp_path)[0].risk_grade is None


def test_missing_folder_says_which_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="01.원천데이터"):
        load_aihub_securities(tmp_path)


def test_data_dir_env(monkeypatch, tmp_path):
    monkeypatch.delenv("AIHUB_DATA_DIR", raising=False)
    with pytest.raises(RuntimeError, match="AIHUB_DATA_DIR"):
        aihub_data_dir()
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp_path))
    assert aihub_data_dir() == tmp_path


def test_normalize_name():
    assert normalize_name(" 가짜  채권\t펀드 ") == "가짜채권펀드"
```

- [ ] **Step 2: 실패 확인** — `.venv/Scripts/python.exe -m pytest tests/core/test_catalog.py -v` → `ModuleNotFoundError: core.catalog`
- [ ] **Step 3: `core/catalog.py` 구현.** 위 표대로 옮긴다. 결과는 `product_id` 순으로 정렬한다. ID가 겹치면 `ValueError`를 낸다. 모듈 맨 위에 "실제 데이터 모양은 2026-12-21에 집계로 확인했다"는 한 줄 주석을 둔다.
- [ ] **Step 4: 통과 확인** — 같은 명령 → 6 passed
- [ ] **Step 5: 커밋** — `git add core/catalog.py tests/core/test_catalog.py && git commit -m "feat: AI Hub 증권 상품 불러오기"`

---

### Task 2: 임베딩 연결

**Files:**
- Create: `search/__init__.py`, `search/embedder.py`
- Modify: `pyproject.toml` (`packages`에 `"search"` 추가, 의존성에 `"numpy>=1.26"` 추가), `.gitignore` (`*.npz` 추가)
- Test: `tests/search/test_embedder.py`

**Interfaces:**
- Produces (`search/embedder.py`):
  - `DEFAULT_EMBED_MODEL = "bge-m3"`
  - `class SearchError(Exception)` — 검색 단계의 모든 실패(임베딩 서버, 색인 불일치)
  - `class Embedder(Protocol)`: 속성 `model: str`, 메서드 `embed(texts: list[str]) -> list[list[float]]`
  - `class FakeEmbedder`: `FakeEmbedder(vocab: list[str])`, `model = "fake"`. 글마다 `vocab`의 단어가 몇 번 나오는지 센 벡터를 돌려준다. `calls: list[list[str]]`에 받은 글을 쌓는다.
  - `class OllamaEmbedder`: `OllamaEmbedder(model: str | None = None, host: str | None = None, client=None, batch_size: int = 32)`. 모델은 인자, `OLLAMA_EMBED_MODEL`, `DEFAULT_EMBED_MODEL` 순으로 정한다. `embed`는 `batch_size`개씩 `client.embed(model=self.model, input=batch, options={"num_gpu": 0})`를 부르고 `response.embeddings`를 이어 붙인다. 클라이언트가 내는 예외는 `SearchError`로 바꿔 던진다(원인 유지).

- [ ] **Step 1: 실패하는 테스트 쓰기** (`tests/search/test_embedder.py`)

```python
from types import SimpleNamespace

import pytest

from search.embedder import DEFAULT_EMBED_MODEL, FakeEmbedder, OllamaEmbedder, SearchError


class StubClient:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def embed(self, **kwargs):
        if self.fail:
            raise ConnectionError("server down")
        self.calls.append(kwargs)
        return SimpleNamespace(embeddings=[[float(len(t))] for t in kwargs["input"]])


def test_fake_embedder_counts_vocab_words():
    e = FakeEmbedder(["채권", "주식"])
    assert e.embed(["채권 채권 주식", "예금"]) == [[2.0, 1.0], [0.0, 0.0]]
    assert e.calls == [["채권 채권 주식", "예금"]]


def test_ollama_embedder_batches_on_cpu_and_keeps_order():
    client = StubClient()
    e = OllamaEmbedder(client=client, batch_size=2)
    assert e.embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert [c["input"] for c in client.calls] == [["a", "bb"], ["ccc"]]
    assert all(c["model"] == DEFAULT_EMBED_MODEL and c["options"] == {"num_gpu": 0} for c in client.calls)


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "other-model")
    assert OllamaEmbedder(client=StubClient()).model == "other-model"
    assert OllamaEmbedder(model="explicit", client=StubClient()).model == "explicit"


def test_server_failure_becomes_search_error():
    with pytest.raises(SearchError):
        OllamaEmbedder(client=StubClient(fail=True)).embed(["a"])


def test_empty_input_makes_no_call():
    client = StubClient()
    assert OllamaEmbedder(client=client).embed([]) == []
    assert client.calls == []
```

- [ ] **Step 2: 실패 확인** — `.venv/Scripts/python.exe -m pytest tests/search/test_embedder.py -v` → `ModuleNotFoundError: search`
- [ ] **Step 3: 구현.** `agents/llm.py`의 `OllamaLLM`과 같은 모양으로 쓴다(`client`가 없을 때만 `ollama`를 불러온다). `pyproject.toml`과 `.gitignore`를 고치고 `.venv/Scripts/python.exe -m pip install -e .[dev]`로 numpy를 설치한다.
- [ ] **Step 4: 통과 확인** — 같은 명령 → 5 passed. 이어서 전체 테스트 `-W error` 통과.
- [ ] **Step 5: 커밋** — `git commit -m "feat: 임베딩 연결(FakeEmbedder, OllamaEmbedder)"`

---

### Task 3: 색인과 검색

**Files:**
- Create: `search/index.py`
- Test: `tests/search/test_index.py`

**Interfaces:**
- Consumes: `search.embedder.Embedder`, `SearchError`, `core.models.Product`
- Produces (`search/index.py`):
  - `product_text(product: Product) -> str` — `f"{product.product_name} ({product.product_type})\n{product.description}"`
  - `class ProductIndex`: 속성 `model: str`, `ids: list[str]`, `vectors: np.ndarray`(float32, 행마다 길이 1로 정규화. 길이 0인 벡터는 그대로 0). `save(path: Path) -> None`은 `np.savez`로 `model`, `ids`, `vectors`를 저장한다.
  - `build_index(products: list[Product], embedder: Embedder) -> ProductIndex`
  - `load_index(path: Path) -> ProductIndex` (파일이 없으면 `SearchError("색인 파일이 없습니다: <path>")`)
  - `class Retriever`: `Retriever(index: ProductIndex, embedder: Embedder)`. 만들 때 `index.model != embedder.model`이면 `SearchError("색인을 만든 임베딩 모델(<a>)과 지금 모델(<b>)이 다릅니다")`.
    - `top_k(query: str, products: list[Product], k: int) -> list[Product]` — 질문 벡터와 코사인 유사도가 높은 순서. 점수가 같으면 `products`에 들어온 순서를 지킨다. `k`가 상품 수 이상이면 전부를 순서대로 돌려준다. `products`가 비면 임베딩을 부르지 않고 `[]`. 질문 벡터의 길이가 0이면 모든 점수를 0으로 본다(NaN을 만들지 않는다). 색인에 없는 `product_id`가 있으면 `SearchError("색인에 없는 상품이 <n>개 있습니다. 색인을 다시 만드세요")`. 마지막으로 쓴 질문의 벡터를 하나만 기억해, 같은 질문으로 두 번 부를 때 임베딩을 한 번만 부른다.

- [ ] **Step 1: 실패하는 테스트 쓰기** (`tests/search/test_index.py`)

```python
from pathlib import Path

import numpy as np
import pytest

from core.models import Product
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index, load_index, product_text


def product(pid, name, description, ptype="채권형"):
    return Product(product_id=pid, category="증권", product_type=ptype, product_name=name,
                   company="", risk_grade=5, description=description)


BOND = product("P1", "가짜 채권 펀드", "채권 채권 채권에 투자한다")
MIXED = product("P2", "가짜 혼합 펀드", "채권 주식에 투자한다", "혼합형")
STOCK = product("P3", "가짜 주식 펀드", "주식 주식 주식에 투자한다", "주식형")
ALL = [BOND, MIXED, STOCK]


def retriever(products=ALL):
    e = FakeEmbedder(["채권", "주식"])
    return Retriever(build_index(products, e), e), e


def test_product_text_has_name_type_and_description():
    assert product_text(BOND) == "가짜 채권 펀드 (채권형)\n채권 채권 채권에 투자한다"


def test_ranks_by_similarity():
    r, _ = retriever()
    assert [p.product_id for p in r.top_k("주식 펀드 추천", ALL, 2)] == ["P3", "P2"]
    assert [p.product_id for p in r.top_k("채권", ALL, 3)] == ["P1", "P2", "P3"]


def test_only_ranks_the_products_given():
    r, _ = retriever()
    assert [p.product_id for p in r.top_k("주식", [BOND, MIXED], 1)] == ["P2"]


def test_fewer_products_than_k_returns_all_and_empty_makes_no_call():
    r, e = retriever()
    assert len(r.top_k("주식", [BOND], 10)) == 1
    before = len(e.calls)
    assert r.top_k("주식", [], 10) == []
    assert len(e.calls) == before


def test_ties_keep_input_order():
    r, _ = retriever()
    assert [p.product_id for p in r.top_k("예금", [STOCK, BOND, MIXED], 3)] == ["P3", "P1", "P2"]


def test_same_query_embeds_once():
    r, e = retriever()
    before = len(e.calls)
    r.top_k("주식", ALL, 1)
    r.top_k("주식", [BOND], 1)
    assert len(e.calls) == before + 1


def test_product_missing_from_index_raises():
    r, _ = retriever([BOND])
    with pytest.raises(SearchError, match="색인에 없는 상품이 1개"):
        r.top_k("주식", [BOND, STOCK], 2)


def test_save_and_load_roundtrip(tmp_path):
    e = FakeEmbedder(["채권", "주식"])
    index = build_index(ALL, e)
    index.save(tmp_path / "i.npz")
    loaded = load_index(tmp_path / "i.npz")
    assert (loaded.model, loaded.ids) == ("fake", ["P1", "P2", "P3"])
    assert loaded.vectors.dtype == np.float32
    assert np.allclose(loaded.vectors, index.vectors)
    assert np.allclose(np.linalg.norm(loaded.vectors, axis=1), 1.0)


def test_missing_file_and_model_mismatch():
    with pytest.raises(SearchError, match="색인 파일이 없습니다"):
        load_index(Path("no-such.npz"))
    other = FakeEmbedder(["채권"])
    other.model = "other"
    with pytest.raises(SearchError, match="다릅니다"):
        Retriever(build_index(ALL, FakeEmbedder(["채권"])), other)
```

- [ ] **Step 2: 실패 확인** — `.venv/Scripts/python.exe -m pytest tests/search/test_index.py -v` → `ModuleNotFoundError: search.index`
- [ ] **Step 3: 구현.** 정렬은 `np.argsort(-scores, kind="stable")`를 쓴다(같은 점수에서 입력 순서를 지킨다). `np.load`는 `allow_pickle=False`로 부른다.
- [ ] **Step 4: 통과 확인** — 같은 명령 → 9 passed
- [ ] **Step 5: 커밋** — `git commit -m "feat: 상품 색인과 유사도 검색"`

---

### Task 4: 흐름에 검색 단계 넣기

**Files:**
- Modify: `agents/flow.py`, `app/decision_log.py` (`STEP_RETRIEVE = "후보 검색"` 추가)
- Test: `tests/agents/test_flow_retrieval.py`

**Interfaces:**
- Consumes: `search.index.Retriever`, `search.embedder.SearchError`
- Produces:
  - `consult(customer, question, candidates, llm, retriever: Retriever | None = None, top_k: int = TOP_K) -> ConsultResult`
  - `agents/flow.py` 상수: `TOP_K = 10`, `EXCLUSION_TOP_K = 5`, `SEARCH_ERROR_MESSAGE = "상품 검색에 실패했습니다. 다시 시도해 주세요."`

`retriever`가 `None`이면 지금 동작 그대로다. `retriever`가 있을 때의 동작:

1. 단계 순서는 `위험 성향 확인 → 조건 추출 → 적합성 검사 → 후보 검색 → 추천 선택 → 사실 검증`이다. 검색어는 고객 질문 그대로다.
2. **적합성 검사 기록**의 `detail`은 목록 대신 집계다: `{"allowed_count": int, "excluded_count": int, "excluded_by_grade": {"2": 3, ...}}`. 등급이 없는 상품은 키 `"없음"`으로 센다.
3. **후보 검색:** 허용 상품 중 `retriever.top_k(question, allowed, top_k)`가 후보가 된다. 추천 선택과 사실 검증은 이 후보만 쓴다(LLM이 후보 밖 상품을 고르면 지금처럼 `"후보에 없는 상품"`으로 빠진다).
4. **보여 줄 제외 상품:** 제외된 상품 중 `retriever.top_k(question, excluded, EXCLUSION_TOP_K)`에 해당하는 `Exclusion`만 검색 순서대로 `ConsultResult.exclusions`에 남긴다.
5. **후보 검색 기록:** `result`는 `"후보 <n>건"`, `detail`은 `{"query": question, "searched": 허용 상품 수, "shortlist": [후보 ID], "shown_exclusions": [제외 상품 ID]}`.
6. 허용 상품이 0건이면 4번까지 하고 상태 `"추천 없음"`, 문구 `NO_SUITABLE_MESSAGE`로 끝난다. 추천 LLM은 부르지 않는다.
7. 검색이 `SearchError`를 내면 후보 검색 기록의 `result`를 `"오류"`로 남기고 상태 `"오류"`, 문구 `SEARCH_ERROR_MESSAGE`로 끝난다. 이때 `exclusions`는 빈 목록이다.

- [ ] **Step 1: 실패하는 테스트 쓰기** (`tests/agents/test_flow_retrieval.py`). 가상 상품 12개(`fixtures/products.json`)와 가상 고객을 쓴다. 고객 C-C(공격투자형)는 12개가 모두 허용되고, C-A(안정형)는 3개만 허용된다(F-001, F-002, F-012).

```python
import pytest

from agents.flow import SEARCH_ERROR_MESSAGE, consult
from agents.llm import FakeLLM
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index

CONDITIONS = {"purpose": "장기 투자", "period_months": 120, "amount_won": 10000000}
QUESTION = "주식 주식 펀드로 10년 묻어 두려고 합니다."


@pytest.fixture
def retriever(products):
    e = FakeEmbedder(["주식", "채권"])
    return Retriever(build_index(products, e), e)


def steps(result):
    return [e["step"] for e in result.log["entries"]]


def entry(result, step):
    return next(e for e in result.log["entries"] if e["step"] == step)


def test_llm_sees_only_the_shortlist(customer_by_id, products, retriever):
    llm = FakeLLM([CONDITIONS, {"recommendations": []}])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=retriever, top_k=3)
    shortlist = entry(result, "후보 검색")["detail"]["shortlist"]
    assert len(shortlist) == 3
    prompt = llm.calls[1]["user"]
    assert all(f"상품 ID: {pid}" in prompt for pid in shortlist)
    assert sum(f"상품 ID: {p.product_id}" in prompt for p in products) == 3
    assert steps(result) == ["위험 성향 확인", "조건 추출", "적합성 검사", "후보 검색", "추천 선택", "사실 검증"]
    assert entry(result, "후보 검색")["detail"]["searched"] == 12


def test_exclusions_are_bounded_and_log_has_counts(customer_by_id, products, retriever):
    llm = FakeLLM([CONDITIONS, {"recommendations": []}])
    result = consult(customer_by_id["C-A"], QUESTION, products, llm, retriever=retriever)
    assert len(result.exclusions) == 5
    detail = entry(result, "적합성 검사")["detail"]
    assert (detail["allowed_count"], detail["excluded_count"]) == (3, 9)
    assert sum(detail["excluded_by_grade"].values()) == 9
    assert "exclusions" not in detail
    assert entry(result, "후보 검색")["detail"]["shown_exclusions"] == [e.product_id for e in result.exclusions]
    assert len(entry(result, "후보 검색")["detail"]["shortlist"]) == 3


def test_pick_outside_shortlist_is_dropped(customer_by_id, products, retriever):
    llm = FakeLLM([CONDITIONS, {"recommendations": [
        {"product_id": "F-001", "reasons": [{"text": "안정적입니다.", "quote": "언제든 환매할 수 있다"}]}]}])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=retriever, top_k=2)
    assert "F-001" not in entry(result, "후보 검색")["detail"]["shortlist"]
    assert result.status == "추천 없음"
    assert result.dropped[0].reason == "후보에 없는 상품"


def test_search_failure_ends_with_error_status(customer_by_id, products):
    class Broken:
        def top_k(self, query, products, k):
            raise SearchError("down")

    llm = FakeLLM([CONDITIONS])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=Broken())
    assert (result.status, result.message, result.exclusions) == ("오류", SEARCH_ERROR_MESSAGE, [])
    assert entry(result, "후보 검색")["result"] == "오류"
    assert len(llm.calls) == 1


def test_nothing_allowed_ends_without_calling_recommender(customer_by_id, products, retriever):
    risky = [p for p in products if p.risk_grade is not None and p.risk_grade <= 3]
    llm = FakeLLM([CONDITIONS])
    result = consult(customer_by_id["C-A"], QUESTION, risky, llm, retriever=retriever)
    assert result.status == "추천 없음"
    assert 0 < len(result.exclusions) <= 5
    assert len(llm.calls) == 1
```

  가상 상품 글에서 "주식"이 나오는 횟수로 확인해 둔 것: F-008, F-009, F-010은 "주식"만 있어 이 질문의 맨 위에 오고, F-001은 "주식"도 "채권"도 없어 점수가 0이다.

- [ ] **Step 2: 실패 확인** — `.venv/Scripts/python.exe -m pytest tests/agents/test_flow_retrieval.py -v` → `TypeError: consult() got an unexpected keyword argument 'retriever'`
- [ ] **Step 3: 구현.** `build_graph(llm, retriever=None, top_k=TOP_K)`로 넓히고, `retriever`가 있을 때만 검색 노드를 그래프에 넣는다. 상태에 `shortlist: list[Product]`를 두고, 추천 선택과 사실 검증은 `state.get("shortlist", state["allowed"])`를 쓴다.
- [ ] **Step 4: 통과 확인** — 새 테스트 5 passed, 그리고 `.venv/Scripts/python.exe -m pytest -W error` 전체 통과. `git diff --stat tests/agents/test_flow.py`가 비어 있어야 한다(기존 테스트를 고치지 않았다).
- [ ] **Step 5: 커밋** — `git commit -m "feat: 추천 흐름에 후보 검색 단계 추가"`

---

### Task 5: 색인 만들기 명령과 실행 명령

**Files:**
- Create: `search/build.py`
- Modify: `agents/run.py` (`--catalog` 추가), `CLAUDE.md` (명령과 환경 변수 3줄)
- Test: `tests/search/test_build.py`, `tests/agents/test_run.py`(테스트 1개 추가)

**Interfaces:**
- Consumes: `core.catalog.load_aihub_securities`, `aihub_data_dir`, `search.index.build_index`, `load_index`, `Retriever`, `search.embedder.OllamaEmbedder`
- Produces:
  - `search.build.main(argv: list[str] | None = None, embedder: Embedder | None = None) -> int` — `python -m search.build [--out PATH]`. `--out`이 없으면 `PRODUCT_INDEX_PATH`를 쓰고, 둘 다 없으면 `"PRODUCT_INDEX_PATH 환경 변수나 --out이 필요합니다"`를 stderr에 쓰고 2를 돌려준다. 성공하면 `"상품 <n>개, <d>차원, <s>초, 모델 <m>"` 한 줄만 출력한다.
  - `search.build.open_retriever(embedder: Embedder | None = None) -> tuple[list[Product], Retriever]` — `AIHUB_DATA_DIR`의 상품과 `PRODUCT_INDEX_PATH`의 색인으로 만든다.
  - `python -m agents.run --customer C-A --question "..." --catalog` — 가상 상품 대신 `open_retriever()`의 상품과 검색을 쓴다.

- [ ] **Step 1: 실패하는 테스트 쓰기.** `tests/search/test_build.py`: Task 1 테스트의 `write`처럼 `tmp_path`에 가짜 증권 파일 2개를 만들고 `AIHUB_DATA_DIR`를 건 뒤,
  - `main(["--out", str(out)], embedder=FakeEmbedder(["채권"]))`가 0을 돌려주고, 출력이 `"상품 2개, 1차원, "`으로 시작하며, 출력에 상품 이름이 없고, `load_index(out).ids`가 2개다.
  - `--out`도 `PRODUCT_INDEX_PATH`도 없으면 2를 돌려준다.
  - `open_retriever(embedder=FakeEmbedder(["채권"]))`가 `(상품 2개, Retriever)`를 돌려준다.

  `tests/agents/test_run.py`: `--catalog`를 주면 `search.build.open_retriever`를 부르고 그 상품과 `retriever`로 `consult`를 부른다(둘 다 monkeypatch로 바꿔 확인).
- [ ] **Step 2: 실패 확인** — `ModuleNotFoundError: search.build`
- [ ] **Step 3: 구현.** `CLAUDE.md`의 데스크톱 명령 블록에 `python -m search.build`와 `--catalog`를 넣고, 환경 변수 `AIHUB_DATA_DIR`, `PRODUCT_INDEX_PATH`, `OLLAMA_EMBED_MODEL`을 한 줄씩 적는다.
- [ ] **Step 4: 통과 확인** — 전체 테스트 `-W error` 통과
- [ ] **Step 5: 커밋** — `git commit -m "feat: 색인 만들기 명령과 --catalog 실행"`

---

### Task 6: 정답 포함률 재기

**Files:**
- Create: `eval/__init__.py`, `eval/labels.py`, `eval/retrieval_recall.py`
- Modify: `pyproject.toml` (`packages`에 `"eval"` 추가)
- Test: `tests/eval/test_labels.py`, `tests/eval/test_retrieval_recall.py`

**Interfaces:**
- Consumes: `core.catalog.normalize_name`, `rules.suitability.check_suitability`, `search.index.Retriever`
- Produces:
  - `eval.labels.Label` (pydantic): `question: str`, `risk_type: RiskType | None`, `gold_names: list[str]`
  - `eval.labels.load_labels(data_dir: Path, split: Literal["Training", "Validation"]) -> list[Label]` — `<data_dir>/<split>/02.라벨링데이터/` 아래에서 경로에 `"투자성향"`이 든 폴더의 JSON만 읽는다(파일 경로 순). `risk_type`은 질문에 처음 나오는 5단계 단어이고(확인 순서: 공격투자형, 적극투자형, 위험중립형, 안정추구형, 안정형), 없으면 `None`. `product_names`가 문자열로 들어오면 JSON으로 풀고, 안 풀리면 그 문자열 하나짜리 목록으로 본다.
  - `eval.retrieval_recall.measure(labels: list[Label], products: list[Product], retriever, ks: list[int]) -> dict`
  - `python -m eval.retrieval_recall --split Training --limit 200 --seed 0 --k 10 20 50` — `open_retriever()`를 쓰고 `measure` 결과를 JSON 한 덩어리로 출력한다.

`measure`의 계산(질문 하나마다):

1. `risk_type`이 `None`이면 `skipped_no_risk`로 세고 넘어간다.
2. 정답 이름을 `normalize_name`으로 상품에 잇는다. 이름이 같은 상품이 여럿이면 모두 그 정답에 해당한다. 이어지지 않는 정답은 `gold_unlinked`로 센다.
3. `check_suitability`로 허용 상품을 구한다. 정답에 해당하는 상품이 하나도 허용되지 않으면 그 정답은 `gold_unsuitable`로 센다(검색으로는 절대 나올 수 없다).
4. `k`마다 `retriever.top_k(question, allowed, k)`를 구하고, 정답마다 해당 상품 중 하나라도 후보에 있으면 맞힌 것으로 센다.

결과 딕셔너리의 키: `questions`(잰 질문 수), `skipped_no_risk`, `gold_total`, `gold_unlinked`, `gold_unsuitable`, `mean_search_ms`, 그리고 `k`마다 `"recall@<k>"`(맞힌 정답 수 ÷ 이어진 정답 수), `"recall_suitable@<k>"`(맞힌 정답 수 ÷ 이어지고 허용되는 정답 수), `"hit@<k>"`(정답을 하나라도 맞힌 질문 비율). 비율은 소수 넷째 자리까지 반올림한다.

- [ ] **Step 1: 실패하는 테스트 쓰기.**

`tests/eval/test_labels.py`: `tmp_path`에 `Validation/02.라벨링데이터/VL_1.CoT_1.증권_02.투자성향_및_조건기반형/증권_02_00001.json`(BOM 있음)과 다른 유형 폴더의 파일을 하나씩 만든다.
  - 다른 유형 폴더의 파일은 읽지 않는다.
  - 질문 `"저는 적극투자형이고 안정형 상품도 봅니다"` → `risk_type == "적극투자형"`.
  - 5단계 단어가 없는 질문 → `risk_type is None`.
  - `product_names`가 `'["A", "B"]'`(문자열)이면 `["A", "B"]`, `"A"`(JSON이 아닌 문자열)이면 `["A"]`.

`tests/eval/test_retrieval_recall.py`: Task 3 테스트의 `product` 도우미처럼 상품 4개를 만든다. P1 `"가짜 채권 펀드"`(5등급, 설명 "채권 채권"), P2 `"가짜 주식 펀드"`(2등급, "주식 주식"), P3과 P4는 이름이 둘 다 `"같은 이름 펀드"`(5등급, P3 "채권", P4 "예금"). `FakeEmbedder(["채권", "주식"])`로 색인을 만든다.

```python
LABELS = [
    Label(question="안정추구형입니다. 채권 상품 추천", risk_type="안정추구형", gold_names=["가짜 채권 펀드", "같은  이름 펀드", "없는 상품"]),
    Label(question="안정추구형입니다. 주식 상품 추천", risk_type="안정추구형", gold_names=["가짜 주식 펀드"]),
    Label(question="성향 없음", risk_type=None, gold_names=["가짜 채권 펀드"]),
]


def test_measure_counts():
    m = measure(LABELS, PRODUCTS, RETRIEVER, ks=[1, 3])
    assert (m["questions"], m["skipped_no_risk"]) == (2, 1)
    assert (m["gold_total"], m["gold_unlinked"], m["gold_unsuitable"]) == (4, 1, 1)
    assert m["recall@1"] == 0.3333      # 이어진 정답 3개 중 P1 하나
    assert m["recall_suitable@1"] == 0.5
    assert m["recall@3"] == 0.6667      # P1, 그리고 이름이 같은 P3·P4 중 하나
    assert m["recall_suitable@3"] == 1.0
    assert (m["hit@1"], m["hit@3"]) == (0.5, 0.5)
    assert m["mean_search_ms"] >= 0
```

  그리고 CLI 테스트: `open_retriever`를 monkeypatch로 바꾸고 `main(["--split", "Validation", "--k", "1"])`의 출력이 JSON으로 읽히며 `"recall@1"` 키가 있고, 출력에 질문과 상품 이름이 없다.
- [ ] **Step 2: 실패 확인** — `ModuleNotFoundError: eval.labels`
- [ ] **Step 3: 구현.** `--limit`가 있으면 `random.Random(seed).sample`로 뽑는다. 뽑기 전에 `risk_type`이 `None`인 라벨도 포함한 전체에서 뽑는다.
- [ ] **Step 4: 통과 확인** — 전체 테스트 `-W error` 통과
- [ ] **Step 5: 커밋** — `git commit -m "feat: 검색 정답 포함률 측정"`

---

## 데스크톱 실행 (모든 Task가 끝난 뒤, 진행자가 SSH로)

- [ ] 작성자 확인을 받고 `ollama pull bge-m3`
- [ ] 데스크톱 저장소를 `feat/rag-retrieval`로 맞추고 `pip install -e .[dev]`, 전체 테스트 통과 확인
- [ ] `AIHUB_DATA_DIR`와 `PRODUCT_INDEX_PATH`(저장소 밖, 예: `D:\aihub\71938\index\securities-bge-m3.npz`)를 걸고 `python -m search.build`. 출력 한 줄(상품 수 8,000, 차원, 걸린 시간)을 기록한다.
- [ ] `python -m eval.retrieval_recall --split Training --limit 200 --seed 0 --k 10 20 50`. 결과 JSON을 `docs/process/`의 기록 파일에 옮긴다. **검증 폴더(`--split Validation`)는 12/27 최종 평가 때 한 번만 돌린다** (설계 2장 반목표: 테스트 세트를 보면서 고치지 않는다).
- [ ] 추천 모델이 올라간 상태에서 검색 한 번이 얼마나 걸리는지(`mean_search_ms`)와, 검색 뒤에도 `ollama ps`에 추천 모델이 GPU 100%로 남아 있는지 확인한다. 밀려나면 Global Constraints의 CPU 설정을 다시 본다.
- [ ] `recall_suitable@10`이 낮으면(기준은 결과를 보고 작성자와 정한다) 검색어와 상품 글 구성을 개발용 표본으로만 고친다.

## Self-Review

- **Spec coverage:** 진행 계획 2장의 1(색인) → Task 2·3·5, 2(찾는 순서) → Task 4, 3(재는 숫자) → Task 6, 4(평가와의 관계) → `consult()`에 `retriever`를 주지 않으면 그대로라는 제약과 Task 4 Step 4. 5(시간)는 데스크톱 실행에서 잰다. "검색까지 포함한 전체 흐름 숫자"는 2/3 평가 계획서가 `consult(..., retriever=...)`로 잰다.
- **이 계획서가 정한 것 (설계에 없던 판단):** 제외 상품을 5건만 보여 주는 것, 검색어를 질문 그대로 쓰는 것, 임베딩을 CPU로 돌리는 것, 상품 ID를 파일 이름의 해시로 만드는 것, 설명에 `investment_strategy`만 넣는 것. 수익률 같은 다른 필드를 설명에 넣을지는 2/3 계획서에서 사실 검증과 함께 정한다.
