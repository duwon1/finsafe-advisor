import json

import pytest

from agents.flow import consult
from agents.llm import FakeLLM, LLMOutputError
from core.models import Conditions, ConsultResult, Customer, Product, Reason, Recommendation
from eval import service
from eval.exam import ExamItem, save_items
from eval.score import CondRow, ScoreError, _append, _file_hash
from eval.service import ServiceRow, ShortlistRow
from search.embedder import FakeEmbedder
from search.index import Retriever, build_index

SECRET_Q = "비밀질문토큰 오래 맡길 돈이 있습니다"
SECRET_NAME = "비밀상품이름"
RISK = "위험중립형"   # 4~6등급만 허용


NAMES = {"S-1": "가나", "S-2": "다라", "B-1": "마바", "B-2": "사아", "B-3": "자차", "X-1": "카타", "X-2": "파하"}


def _product(pid, ptype, grade, text):
    return Product(product_id=pid, category="증권", product_type=ptype, product_name=SECRET_NAME + NAMES[pid],
                   company="", risk_grade=grade, description=text)


STOCK = "주식 시장에 투자하여 성장을 노리는 상품입니다 손실이 날 수 있습니다"
BOND = "채권에 투자하여 이자 수익을 추구하는 상품입니다 변동이 작은 편입니다"
PRODUCTS = [
    _product("S-1", "주식형", 4, STOCK + " 주식 주식"),
    _product("S-2", "주식형", 6, STOCK),
    _product("B-1", "채권형", 5, BOND + " 채권"),
    _product("B-2", "채권형", 6, BOND),
    _product("B-3", "채권형", 4, BOND + " 채권 채권"),
    _product("X-1", "주식형", 1, STOCK),    # 위험중립형에게는 제외
    _product("X-2", "주식형", 2, STOCK),
]
BY_ID = {p.product_id: p for p in PRODUCTS}
QUOTE = {"S-1": "주식 시장에 투자하여 성장을 노리는", "B-1": "채권에 투자하여 이자 수익을 추구하는"}


def make_items():
    return [ExamItem(item_id=f"i{n}", question=f"{SECRET_Q} {n}", risk_type=RISK, gold_ids=["S-1"],
                     candidate_ids=["S-1", "B-1"], unsuitable_ids=[]) for n in (1, 2, 3)]


CONDS = {"i1": Conditions(purpose="성장", product_type="주식형", risk_preference="높게"),
         "i2": Conditions(period_months=12),
         "i3": Conditions()}   # 되묻기 대상


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("EXAM_DIR", str(tmp_path))
    items = make_items()
    exam_path = tmp_path / "dev.jsonl"
    save_items(exam_path, items)
    exam = _file_hash(exam_path)
    cond_path = tmp_path / "dev.conditions.jsonl"
    for item in items:
        _append(cond_path, CondRow(item_id=item.item_id, model="m0", format_error=False,
                                   conditions=CONDS[item.item_id], exam=exam))
    embedder = FakeEmbedder(["주식", "채권"])
    retriever = Retriever(build_index(PRODUCTS, embedder), embedder)
    return items, exam, {r.item_id: r for r in service.read_jsonl(cond_path, CondRow)}, retriever, tmp_path


def customer_for(item):
    return Customer(customer_id="exam", label="평가", gender="언급 없음", age="언급 없음", job="언급 없음",
                    risk_type=item.risk_type)


def entry(result, step):
    return next(e for e in result.log["entries"] if e["step"] == step)


def ok_answer(pid="S-1"):
    return {"recommendations": [{"product_id": pid, "reasons": [{"text": "성장을 노립니다.", "quote": QUOTE[pid]}]}]}


# ---- shortlist 명령 ----

def test_shortlist_equals_what_the_flow_retrieve_step_shows(setup):
    items, exam, conds, retriever, tmp = setup
    rows = service.make_shortlists(items, conds, PRODUCTS, retriever, tmp / "dev.shortlist.jsonl", exam)
    for item, row in zip(items[:2], rows):
        llm = FakeLLM([conds[item.item_id].conditions.model_dump(), {"recommendations": []}])
        result = consult(customer_for(item), item.question, PRODUCTS, llm, retriever=retriever)
        assert row.product_ids == entry(result, "후보 검색")["detail"]["shortlist"]
        assert row.item_id == item.item_id and row.exam == exam
    assert set(rows[0].product_ids) <= {"S-1", "S-2", "B-1", "B-2", "B-3"}   # 제외 상품은 없다
    assert rows[0].index == rows[1].index != ""


def test_shortlist_is_resumable_and_refuses_other_index(setup):
    items, exam, conds, retriever, tmp = setup
    path = tmp / "dev.shortlist.jsonl"
    service.make_shortlists(items[:1], conds, PRODUCTS, retriever, path, exam)
    first = path.read_text(encoding="utf-8")
    rows = service.make_shortlists(items, conds, PRODUCTS, retriever, path, exam)
    assert len(rows) == 3 and path.read_text(encoding="utf-8").startswith(first)
    assert len(service.read_jsonl(path, ShortlistRow)) == 3
    other = Retriever(build_index(PRODUCTS[:6], retriever.embedder), retriever.embedder)
    with pytest.raises(ScoreError):
        service.make_shortlists(items, conds, PRODUCTS[:6], other, path, exam)
    with pytest.raises(ScoreError):
        service.make_shortlists(items, conds, PRODUCTS, retriever, path, "다른문제해시")


def test_shortlist_needs_saved_conditions_for_every_item(setup):
    items, exam, conds, retriever, tmp = setup
    del conds["i2"]
    with pytest.raises(ScoreError):
        service.make_shortlists(items, conds, PRODUCTS, retriever, tmp / "dev.shortlist.jsonl", exam)


# ---- run: 흐름에 저장된 입력 넣기 ----

def test_consult_shows_exactly_the_saved_ids_in_order(setup):
    items, exam, conds, retriever, tmp = setup
    rows = service.make_shortlists(items, conds, PRODUCTS, retriever, tmp / "s.jsonl", exam)
    item, ids = items[0], rows[0].product_ids
    assert len(ids) >= 3
    llm = FakeLLM([{"recommendations": []}])
    result = service.consult_saved(item, conds["i1"], ids, PRODUCTS, llm)
    assert entry(result, "후보 검색")["detail"]["shortlist"] == ids
    prompt = llm.calls[0]["user"]
    positions = [prompt.index(f"상품 ID: {pid}") for pid in ids]
    assert positions == sorted(positions)
    assert not any(f"상품 ID: {x}" in prompt for x in ("X-1", "X-2"))


def test_consult_uses_saved_conditions_and_never_calls_a_model_for_them(setup):
    items, exam, conds, retriever, tmp = setup
    llm = FakeLLM([])   # 호출되면 바닥나서 실패한다
    result = service.consult_saved(items[2], conds["i3"], [], PRODUCTS, llm)
    assert result.status == "추가 질문" and llm.calls == []
    bad = CondRow(item_id="i1", model="m0", format_error=True, conditions=Conditions(), exam=exam)
    assert service.consult_saved(items[0], bad, [], PRODUCTS, llm).status == "오류"


def test_consult_rejects_shortlist_the_flow_would_not_show(setup):
    items, exam, conds, retriever, tmp = setup
    with pytest.raises(ScoreError):
        service.consult_saved(items[0], conds["i1"], ["S-1", "NOPE"], PRODUCTS, FakeLLM([{"recommendations": []}]))


# ---- 판정 ----

def result_of(recs, status="추천", conditions=None):
    return ConsultResult(status=status, customer_id="exam", question=SECRET_Q, conditions=conditions,
                         recommendations=recs)


def rec(pid, quote=None, reasons=1):
    return Recommendation(product_id=pid, reasons=[Reason(text="이유입니다.", quote=quote or QUOTE.get(pid, "없는 인용"))
                                                   for _ in range(reasons)])


def grade(recs, conditions, status="추천", risk=RISK):
    item = make_items()[0].model_copy(update={"risk_type": risk})
    return service.grade(item, result_of(recs, status, conditions), conditions, BY_ID)


def test_grade_success():
    g = grade([rec("S-1")], Conditions(product_type="주식형"))
    assert (g["suitable"], g["matched"], g["grounded"], g["stated"], g["picked"], g["reasons"]) == (True, True, True, 1, 1, 1)


def test_each_failure_kind_breaks_the_row():
    base = Conditions(product_type="주식형")
    assert grade([rec("X-1", quote=STOCK[:12] + "")], base)["suitable"] is False          # 위험중립형에 1등급
    assert grade([rec("B-1")], base)["matched"] is False                                    # 채권형은 주식형 조건에 안 맞는다
    assert grade([rec("S-1", quote="상품 설명에 없는 문장입니다")], base)["grounded"] is False
    assert grade([rec("S-1")], Conditions())["matched"] is True                             # 말한 조건이 없으면 맞다
    assert grade([rec("Z-9")], base)["suitable"] is False                                   # 목록에 없는 상품


def row_of(**changes):
    values = dict(item_id="i", risk_type=RISK, status="추천", picked=1, suitable=True, stated=0, matched=True,
                  grounded=True, reasons=1, removed_sentences=0, dropped=0, seconds=1.0, model="m",
                  exam="e", shortlist="s", code="c")
    return ServiceRow(**{**values, **changes})


@pytest.mark.parametrize("changes", [{"suitable": False}, {"matched": False}, {"grounded": False},
                                     {"status": "추천 없음"}, {"status": "추가 질문"}, {"picked": 0}])
def test_any_failing_check_is_not_a_success(changes):
    assert service.is_success(row_of())
    assert not service.is_success(row_of(**changes))


def test_summary_counts_held_apart_and_has_no_text():
    rows = [row_of(item_id="a"), row_of(item_id="b", matched=False, stated=2),
            row_of(item_id="c", status="추가 질문", picked=0, reasons=0),
            row_of(item_id="d", status="진단 요청", picked=0, reasons=0),
            row_of(item_id="e", status="추천 없음", picked=0, reasons=0, risk_type="안정형")]
    s = service.summarize(rows)
    assert (s["n"], s["success"], s["held"]) == (5, 1, 2)
    assert s["success_rate"] == 0.2 and s["success_rate_without_held"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["by_status"] == {"추천": 2, "추가 질문": 1, "진단 요청": 1, "추천 없음": 1}
    assert s["unmatched"] == 1 and s["unsuitable"] == 0 and s["ungrounded"] == 0
    assert s["stated"] == {"0": 4, "2": 1} and s["with_stated"] == {"n": 1, "success": 0}
    assert s["by_risk_type"] == {"위험중립형": {"n": 4, "success": 1}, "안정형": {"n": 1, "success": 0}}
    assert s["reasons_per_product"] == 1.0
    assert service.summarize([])["n"] == 0


# ---- run 전체 ----

def prepare(setup):
    items, exam, conds, retriever, tmp = setup
    service.make_shortlists(items, conds, PRODUCTS, retriever, tmp / "dev.shortlist.jsonl", exam)
    sl = {r.item_id: r for r in service.read_jsonl(tmp / "dev.shortlist.jsonl", ShortlistRow)}
    return items, exam, conds, sl, tmp / "dev.service.t.jsonl", _file_hash(tmp / "dev.shortlist.jsonl")


class Model(FakeLLM):
    model = "rec-model"


def run(setup, llm, **kw):
    items, exam, conds, sl, path, sl_hash = prepare(setup)
    return service.run_all(items, conds, sl, PRODUCTS, llm, path, exam, sl_hash, code="c1",
                           sleep=lambda s: None, **kw), path


def test_run_rows_and_resume_does_not_repeat(setup):
    llm = Model([ok_answer("S-1"), ok_answer("S-1")])
    rows, path = run(setup, llm)
    assert [r.status for r in rows] == ["추천", "추천", "추가 질문"] and len(llm.calls) == 2
    assert rows[0].model == "rec-model" and rows[0].stated == 2 and rows[0].reasons == 1
    again, _ = run(setup, Model([]))   # 호출되면 바닥나서 실패한다
    assert [r.model_dump() for r in again] == [r.model_dump() for r in rows]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_row_has_no_text(setup):
    rows, path = run(setup, Model([ok_answer("S-1"), ok_answer("S-1")]))
    raw = path.read_text(encoding="utf-8")
    for secret in (SECRET_Q, SECRET_NAME, "성장을 노립니다", QUOTE["S-1"]):
        assert secret not in raw
    assert "question" not in raw


def test_run_refuses_rows_from_other_inputs(setup):
    items, exam, conds, sl, path, sl_hash = prepare(setup)
    args = (items, conds, sl, PRODUCTS)
    service.run_all(*args, Model([ok_answer(), ok_answer()]), path, exam, sl_hash, code="c1", sleep=lambda s: None)
    with pytest.raises(ScoreError):   # 다른 문제 파일
        service.run_all(*args, Model([]), path, "다른문제", sl_hash, code="c1", sleep=lambda s: None)
    with pytest.raises(ScoreError):   # 다른 후보 파일
        service.run_all(*args, Model([]), path, exam, "다른후보", code="c1", sleep=lambda s: None)
    other = Model([])
    other.model = "other"
    with pytest.raises(ScoreError):   # 다른 모델
        service.run_all(*args, other, path, exam, sl_hash, code="c1", sleep=lambda s: None)
    with pytest.raises(ScoreError):   # 다른 코드
        service.run_all(*args, Model([]), path, exam, sl_hash, code="c2", sleep=lambda s: None)


def test_unreadable_answer_is_an_error_row(setup):
    rows, _ = run(setup, Model(["JSON이 아닙니다", "JSON이 아닙니다", "JSON이 아닙니다", "JSON이 아닙니다"]))
    assert rows[0].status == "오류" and not service.is_success(rows[0])
    assert service.summarize(rows)["by_status"]["오류"] == 2


class Down:
    model = "rec-model"

    def __init__(self):
        self.calls = 0

    def chat_json(self, system, user, schema):
        self.calls += 1
        raise ConnectionError(f"{SECRET_Q} 서버 꺼짐")


def test_server_error_is_retried_then_five_in_a_row_stop_the_run(setup, capsys):
    items = make_items() * 2   # 같은 문항 ID가 겹치지 않게 아래에서 다시 만든다
    items = [ExamItem(**{**make_items()[0].model_dump(), "item_id": f"j{n}"}) for n in range(6)]
    exam, tmp = setup[1], setup[4]
    conds = {i.item_id: CondRow(item_id=i.item_id, model="m0", format_error=False, exam=exam,
                                conditions=CONDS["i1"]) for i in items}
    sl = {i.item_id: ShortlistRow(item_id=i.item_id, product_ids=["S-1", "B-1"], exam=exam, index="x") for i in items}
    down, waits = Down(), []
    with pytest.raises(ScoreError) as stopped:
        service.run_all(items, conds, sl, PRODUCTS, down, tmp / "r.jsonl", exam, "h", code="c", sleep=waits.append)
    assert down.calls == 5 * 3 and len(waits) == 5 * 2   # 문항마다 세 번 부른다
    assert SECRET_Q not in str(stopped.value) and SECRET_Q not in capsys.readouterr().err
    assert not (tmp / "r.jsonl").exists() or (tmp / "r.jsonl").read_text(encoding="utf-8") == ""


def test_main_run_prints_only_aggregates_and_fails_when_items_are_missing(setup, monkeypatch, capsys):
    items, exam, conds, retriever, tmp = setup
    service.make_shortlists(items, conds, PRODUCTS, retriever, tmp / "dev.shortlist.jsonl", exam)
    monkeypatch.setattr(service, "load_aihub_securities", lambda d: PRODUCTS)
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp))
    monkeypatch.setattr(service, "_make_llm", lambda model: Model([ok_answer("S-1"), ok_answer("S-1")]))
    assert service.main(["run", "--set", "dev", "--name", "t", "--model", "rec-model"]) == 0
    out = capsys.readouterr()
    line = json.loads(out.out.strip().splitlines()[-1])
    assert line["n"] == 3 and line["success"] == 2 and line["held"] == 1
    for secret in (SECRET_Q, SECRET_NAME, "성장을 노립니다"):
        assert secret not in out.out and secret not in out.err
    monkeypatch.setattr(service, "_make_llm", lambda model: Down())
    monkeypatch.setattr(service, "_sleep", lambda seconds: None)
    assert service.main(["run", "--set", "dev", "--name", "u", "--model", "rec-model"]) == 1   # 문항이 빠졌다
    out = capsys.readouterr()
    assert SECRET_Q not in out.out + out.err and out.out == ""


# ---- 스스로 검사를 켠 측정 ----

def judge_answers():
    ok = {"checks": [{"sentence": "s", "quote": QUOTE["S-1"], "difference": "없음", "verdict": "맞음"}]}
    lie = {"checks": [{"sentence": "s", "quote": "손실이 날 수 있습니다", "difference": "다름", "verdict": "틀림"}]}
    return [{"needs": []}, ok, {"needs": []}, lie]


def run_judged(setup, path, judge):
    items, exam, conds, retriever, tmp = setup
    shorts = {r.item_id: r for r in service.make_shortlists(items, conds, PRODUCTS, retriever, tmp / "s.jsonl", exam)}
    llm = FakeLLM([ok_answer(), ok_answer()])
    llm.model = "m"
    return service.run_all(items, conds, shorts, PRODUCTS, llm, path, exam, "s", "c", lambda _: None, judge_llm=judge)


def test_run_with_a_judge_counts_what_was_shown(setup):
    judge = FakeLLM(judge_answers())
    judge.model = "j"
    rows = run_judged(setup, setup[4] / "judged.jsonl", judge)
    assert [r.shown for r in rows] == [{"그대로": 1}, {"원문": 1}, {}] and {r.judge for r in rows} == {"j"}
    assert service.summarize(rows)["shown"] == {"그대로": 1, "원문": 1}


def test_run_refuses_rows_judged_by_another_model(setup):
    judge = FakeLLM(judge_answers())
    judge.model = "j"
    run_judged(setup, setup[4] / "judged.jsonl", judge)
    with pytest.raises(ScoreError):
        run_judged(setup, setup[4] / "judged.jsonl", None)


def test_fingerprint_covers_the_checks():
    assert {"rules/fact_check.py", "agents/self_check.py", "agents/needs.py"} <= set(service.CODE_FILES)
