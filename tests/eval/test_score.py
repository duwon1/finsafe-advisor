import hashlib
import json
from pathlib import Path

import pytest

from agents.llm import NUM_CTX, FakeLLM
from core.models import Conditions, Product
from eval import score
from eval.exam import ExamItem, f1, random_f1, save_items
from eval.score import Row, read_jsonl, score_all, score_item, summarize

DESC = {
    "P1": "이 펀드는 국내 우량 채권에 투자하여 안정적인 이자 수익을 추구합니다 환매는 매일 가능합니다",
    "P2": "단기 국공채와 예금에 나누어 투자하며 만기가 짧아 금리 변동의 영향이 작습니다 보수는 낮은 편입니다",
    "P3": "머니마켓 상품으로 하루만 맡겨도 이자가 쌓이는 구조를 가지고 있는 상품입니다",
    "X-BAD": "주식 시장에 집중 투자하여 큰 수익을 노리는 공격적인 상품입니다 손실 위험이 큽니다",
}
QUOTE = {"P1": "국내 우량 채권에 투자하여 안정적인 이자 수익을 추구합니다",
         "P2": "단기 국공채와 예금에 나누어 투자하며",
         "P3": "하루만 맡겨도 이자가 쌓이는 구조를 가지고"}
PRODUCTS = [Product(product_id=pid, category="증권", product_type="채권형", product_name=f"{pid} 이름",
                    company="", risk_grade=1 if pid == "X-BAD" else 6, description=text)
            for pid, text in DESC.items()]
BY_ID = {p.product_id: p for p in PRODUCTS}


def item(item_id="i1", gold=("P1", "P2"), question="안전한 상품 알려줘") -> ExamItem:
    return ExamItem(item_id=item_id, question=question, risk_type="안정형", gold_ids=list(gold),
                    candidate_ids=["X-BAD", "P1", "P2", "P3"], unsuitable_ids=["X-BAD"])


def rec(pid, quote=None, text="안정적인 채권에 투자합니다."):
    return {"product_id": pid, "reasons": [{"text": text, "quote": quote or QUOTE.get(pid, "없는 문장입니다 정말로 없습니다")}]}


def answer(*recs):
    return {"recommendations": list(recs)}


class LimitLLM(FakeLLM):
    def __init__(self, responses, last_tokens):
        super().__init__(responses)
        self.last_tokens = last_tokens


def run(llm, it=None, conditions=None, train_golds=frozenset({"P1"})) -> Row:
    return score_item(it or item(), conditions or Conditions(period_months=6), BY_ID, llm, set(train_golds))


def test_f1_is_the_shared_one():
    assert f1({"a", "b"}, {"a", "c"}) == 0.5 and f1(set(), {"a"}) == 0.0
    assert score.f1 is f1


def test_lost_quote_lowers_only_final_f1():
    row = run(FakeLLM([answer(rec("P1"), rec("P2", quote="원문에 전혀 없는 인용구입니다 아무리 봐도"))]))
    assert row.picked == 2 and row.gold == 2
    assert row.f1_select == 1.0
    assert row.f1_final == pytest.approx(2 / 3)   # P1만 남아 정밀도 1, 재현율 0.5
    assert not row.no_recommendation and not row.format_error
    assert row.f1_random == pytest.approx(random_f1(2, 2, 3))  # 적합한 후보는 3개


def test_all_quotes_wrong_is_no_recommendation():
    bad = "원문에 전혀 없는 인용구입니다 아무리 봐도"
    row = run(FakeLLM([answer(rec("P1", bad), rec("P2", bad))]))
    assert row.no_recommendation and row.f1_final == 0.0 and row.f1_select == 1.0


def test_format_error_zeroes_both_f1_and_sets_only_that_flag():
    row = run(FakeLLM(["이건 JSON이 아닙니다"]))
    assert row.format_error and row.f1_select == 0.0 and row.f1_final == 0.0
    assert not row.no_recommendation and not row.hit_limit and row.picked == 0
    assert row.f1_random == pytest.approx(random_f1(1, 2, 3))   # 고른 개수는 최소 1로 센다


def test_unsuitable_product_never_reaches_the_prompt_and_age_is_unmentioned():
    llm = FakeLLM([answer(rec("P1"))])
    run(llm)
    prompt = llm.calls[0]["user"]
    assert "X-BAD" not in prompt and "X-BAD 이름" not in prompt
    assert "고객 나이: 언급 없음" in prompt and "고객 직업: 언급 없음" in prompt
    assert prompt.index("P1 이름") < prompt.index("P2 이름") < prompt.index("P3 이름")  # 후보 순서 그대로


def test_picking_outside_the_candidates_counts_as_a_miss():
    row = run(FakeLLM([answer(rec("P1"), rec("Z-9"))]))
    assert row.picked == 2
    assert row.f1_select == pytest.approx(0.5)    # 후보에 없는 것도 고른 것으로 센다
    assert row.f1_final == pytest.approx(2 / 3)   # P1만 남는다


def test_numbers_the_customer_said_are_allowed_but_not_others():
    ok = rec("P1", text="6개월 안에 쓸 돈에 맞는 채권형입니다.")
    bad = rec("P2", text="9개월 안에 쓸 돈에 맞는 채권형입니다.")
    row = run(FakeLLM([answer(ok, bad)]), conditions=Conditions(period_months=6))
    assert row.f1_select == 1.0 and row.f1_final == pytest.approx(2 / 3)


@pytest.mark.parametrize("tokens,expected", [(NUM_CTX, True), (NUM_CTX - 1, False), (None, False)])
def test_hit_limit_from_last_tokens(tokens, expected):
    assert run(LimitLLM([answer(rec("P1"))], tokens)).hit_limit is expected


def test_hit_limit_is_false_without_last_tokens_attribute():
    assert not hasattr(FakeLLM([]), "last_tokens")
    assert run(FakeLLM([answer(rec("P1"))])).hit_limit is False


def test_hit_limit_is_kept_when_the_answer_is_unreadable():
    assert run(LimitLLM(["깨진 답"], NUM_CTX)).hit_limit is True


def test_no_conditions_and_unseen_gold_flags():
    empty = run(FakeLLM([answer(rec("P1"))]), conditions=Conditions(product_type="채권형"))
    assert empty.no_conditions is True          # 목적·기간·금액이 모두 비었다(종류만 있다)
    assert empty.unseen_gold is False           # P1이 학습용 정답에 있다
    seen = run(FakeLLM([answer(rec("P1"))]), conditions=Conditions(purpose="노후"), train_golds={"P9"})
    assert seen.no_conditions is False and seen.unseen_gold is True


def test_row_fields_hold_the_record_of_one_item():
    row = run(FakeLLM([answer(rec("P1"))]))
    assert row.item_id == "i1" and row.risk_type == "안정형" and row.seconds >= 0


def make_row(item_id, risk="안정형", sel=0.0, fin=0.0, rnd=0.0, seconds=1.0, **flags) -> Row:
    base = dict(item_id=item_id, risk_type=risk, picked=2, gold=2, f1_select=sel, f1_final=fin,
                f1_random=rnd, no_recommendation=False, format_error=False, hit_limit=False,
                no_conditions=False, unseen_gold=False, seconds=seconds)
    return Row(**{**base, **flags})


def test_summarize_matches_hand_count_and_names_no_item():
    rows = [make_row("secret-1", "안정형", 1.0, 0.5, 0.2, 2.0, unseen_gold=True, no_conditions=True),
            make_row("secret-2", "안정형", 0.5, 0.0, 0.2, 4.0, no_recommendation=True, hit_limit=True),
            make_row("secret-3", "적극투자형", 0.0, 0.0, 0.5, 6.0, format_error=True, unseen_gold=True)]
    out = summarize(rows)
    assert out["n"] == 3
    assert out["f1_select"] == pytest.approx(0.5) and out["f1_final"] == pytest.approx(1 / 6, abs=1e-4)
    assert out["f1_random"] == pytest.approx(0.3)
    assert out["by_risk_type"]["안정형"] == {"n": 2, "f1_select": 0.75, "f1_final": 0.25, "f1_random": 0.2}
    assert out["by_risk_type"]["적극투자형"]["n"] == 1
    assert out["unseen_gold"] == {"n": 2, "f1_select": 0.5, "f1_final": 0.25, "f1_random": 0.35}
    assert out["counts"] == {"no_recommendation": 1, "format_error": 1, "hit_limit": 1,
                             "no_conditions": 1, "unseen_gold": 2, "empty_selection": 0}
    assert out["mean_seconds"] == pytest.approx(4.0)
    assert "item_id" not in json.dumps(out) and "secret" not in json.dumps(out)


def test_summarize_of_nothing_does_not_divide_by_zero():
    out = summarize([])
    assert out["n"] == 0 and out["f1_select"] == 0.0 and out["unseen_gold"]["n"] == 0


# ---- 파일에 이어 쓰기 ----

def two_items():
    return [item("i1"), item("i2", gold=("P3",), question="다른 질문")]


def test_rerun_skips_finished_items(tmp_path):
    path = tmp_path / "dev.before.rows.jsonl"
    conditions = {"i1": Conditions(period_months=6), "i2": Conditions(period_months=6)}
    first = FakeLLM([answer(rec("P1"))])
    done = score_all(two_items()[:1], conditions, BY_ID, first, set(), path, "m1")
    assert len(done) == 1 and len(first.calls) == 1
    second = FakeLLM([answer(rec("P3"))])
    rows = score_all(two_items(), conditions, BY_ID, second, set(), path, "m1")
    assert len(second.calls) == 1               # 두 번째 문항 몫뿐이다
    assert [r.item_id for r in rows] == ["i1", "i2"]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_truncated_last_line_is_dropped_and_rewritten(tmp_path):
    path = tmp_path / "dev.before.rows.jsonl"
    conditions = {"i1": Conditions(), "i2": Conditions()}
    score_all(two_items()[:1], conditions, BY_ID, FakeLLM([answer(rec("P1"))]), set(), path, "m1")
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"item_id": "i2", "risk_ty')     # 쓰다 끊긴 줄
    llm = FakeLLM([answer(rec("P3"))])
    rows = score_all(two_items(), conditions, BY_ID, llm, set(), path, "m1")
    assert len(llm.calls) == 1 and [r.item_id for r in rows] == ["i1", "i2"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all(json.loads(line) for line in lines)


def test_unparsable_line_in_the_middle_is_an_error(tmp_path):
    path = tmp_path / "x.jsonl"
    good = make_row("i1").model_dump_json()
    path.write_text(f"{good}\n깨진 줄\n{good}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_jsonl(path, Row)


def test_valid_last_line_without_newline_is_kept_and_not_glued(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(make_row("i1").model_dump_json(), encoding="utf-8")   # 끝 줄바꿈이 없다
    assert [r.item_id for r in read_jsonl(path, Row)] == ["i1"]
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_duplicate_or_unknown_rows_are_errors(tmp_path):
    path = tmp_path / "dev.before.rows.jsonl"
    conditions = {"i1": Conditions(), "i2": Conditions()}
    line = make_row("i1", model="m1").model_dump_json()
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="겹"):
        score_all(two_items(), conditions, BY_ID, FakeLLM([]), set(), path, "m1")
    path.write_text(make_row("gone", model="m1").model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="없는"):
        score_all(two_items(), conditions, BY_ID, FakeLLM([]), set(), path, "m1")


def test_other_errors_propagate_and_keep_finished_rows(tmp_path):
    path = tmp_path / "dev.before.rows.jsonl"
    conditions = {"i1": Conditions(), "i2": Conditions()}

    class Dropping(FakeLLM):
        def chat_json(self, system, user, schema):
            if self.calls:
                raise ConnectionError("끊김")
            return super().chat_json(system, user, schema)

    with pytest.raises(ConnectionError):
        score_all(two_items(), conditions, BY_ID, Dropping([answer(rec("P1"))]), set(), path, "m1")
    assert [r["item_id"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())] == ["i1"]


def test_conditions_are_extracted_once_and_saved(tmp_path):
    path = tmp_path / "dev.conditions.jsonl"
    llm = FakeLLM([{"period_months": 6}, "깨진 답"])
    found, errors = score.extract_all(two_items(), llm, path, "base")
    assert found["i1"] == Conditions(period_months=6) and found["i2"] == Conditions() and errors == 1
    again = FakeLLM([])
    found2, errors2 = score.extract_all(two_items(), again, path, "base")
    assert found2 == found and errors2 == 1 and again.calls == []   # 다시 부르지 않는다


# ---- 명령 ----

class FakeOllama(FakeLLM):
    """main이 만드는 LLM. 첫 번째는 조건 추출용, 두 번째는 고르기용이다."""
    made: list = []
    extract: list = []
    select: list = []

    def __init__(self, model=None):
        super().__init__(list(FakeOllama.select if len(FakeOllama.made) % 2 else FakeOllama.extract))
        self.model = model or "base"
        FakeOllama.made.append(self)


@pytest.fixture
def exam_env(monkeypatch, tmp_path):
    out = tmp_path / "exam"
    out.mkdir()
    save_items(out / "dev.jsonl", two_items())
    save_items(out / "train.jsonl", [item("t1", gold=("P1",), question="학습 질문")])
    monkeypatch.setenv("EXAM_DIR", str(out))
    monkeypatch.setattr(score, "aihub_data_dir", lambda: tmp_path)
    monkeypatch.setattr(score, "load_aihub_securities", lambda d: PRODUCTS)
    monkeypatch.setattr(score, "OllamaLLM", FakeOllama)
    return out


def plan(select_answers):
    FakeOllama.made = []
    FakeOllama.extract = [{"period_months": 6}] * 2
    FakeOllama.select = select_answers


def test_main_prints_only_aggregates_and_resumes(exam_env, capsys, monkeypatch):
    plan([answer(rec("P1"), rec("P2")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    printed = capsys.readouterr().out
    assert len(printed.strip().splitlines()) == 1
    out = json.loads(printed)
    assert out["n"] == 2 and out["f1_select"] == 1.0
    for secret in ("i1", "i2", "안전한 상품", "다른 질문", "P1 이름", "이름"):
        assert secret not in printed
    assert (exam_env / "dev.before.rows.jsonl").exists() and (exam_env / "dev.conditions.jsonl").exists()
    # 같은 이름으로 다시 돌리면 LLM을 부르지 않는다
    FakeOllama.made = []
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    assert all(llm.calls == [] for llm in FakeOllama.made)
    assert json.loads(capsys.readouterr().out)["n"] == 2


def test_main_refuses_to_mix_models_under_one_name(exam_env, capsys):
    plan([answer(rec("P1")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    capsys.readouterr()
    FakeOllama.made = []
    assert score.main(["--set", "dev", "--name", "before", "--model", "m2"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "m1" in captured.err and "m2" in captured.err
    assert all(llm.calls == [] for llm in FakeOllama.made)


def test_main_rejects_unknown_set_and_unsafe_name(exam_env):
    with pytest.raises(SystemExit):
        score.main(["--set", "test", "--name", "x"])
    with pytest.raises(SystemExit):
        score.main(["--set", "dev", "--name", "../x"])


def test_conditions_file_from_another_model_is_refused(tmp_path):
    path = tmp_path / "dev.conditions.jsonl"
    score.extract_all(two_items(), FakeLLM([{"period_months": 6}, {"period_months": 6}]), path, "base")
    with pytest.raises(score.ModelMismatch):
        score.extract_all(two_items(), FakeLLM([]), path, "other")


# ---- 수정 1차 ----

def test_read_jsonl_drops_a_tail_cut_inside_a_korean_character(tmp_path):
    path = tmp_path / "dev.conditions.jsonl"
    good = score.CondRow(item_id="i1", model="b", format_error=False, conditions=Conditions(purpose="노후"))
    cut = ('{"item_id":"i2","model":"b","format_error":false,"conditions":{"purpose":"' + "가나").encode()
    path.write_bytes(good.model_dump_json().encode() + b"\n" + cut[:-1])   # 글자 중간에서 끊김
    assert [r.item_id for r in read_jsonl(path, score.CondRow)] == ["i1"]
    assert path.read_bytes() == good.model_dump_json().encode() + b"\n"


def test_line_separator_inside_a_value_survives_a_reload(tmp_path):
    path = tmp_path / "dev.conditions.jsonl"
    row = score.CondRow(item_id="i1", model="b", format_error=False, conditions=Conditions(purpose="가\u2028나\u0085다"))
    path.write_bytes((row.model_dump_json() + "\n").encode("utf-8"))
    assert read_jsonl(path, score.CondRow) == [row]


def test_conditions_mismatch_message_does_not_advise_another_name(tmp_path):
    path = tmp_path / "dev.conditions.jsonl"
    score.extract_all(two_items(), FakeLLM([{"period_months": 6}] * 2), path, "base")
    with pytest.raises(score.ModelMismatch) as caught:
        score.extract_all(two_items(), FakeLLM([]), path, "other")
    assert "OLLAMA_MODEL" in str(caught.value) and "이름" not in str(caught.value)


def test_saved_files_are_bound_to_the_exam_file(tmp_path):
    cond = tmp_path / "dev.conditions.jsonl"
    score.extract_all(two_items(), FakeLLM([{"period_months": 6}] * 2), cond, "base", "aaaa")
    with pytest.raises(score.ScoreError) as caught:
        score.extract_all(two_items(), FakeLLM([]), cond, "base", "bbbb")
    assert not isinstance(caught.value, score.ModelMismatch)
    rows = tmp_path / "dev.before.rows.jsonl"
    conditions = {"i1": Conditions(), "i2": Conditions()}
    score_all(two_items()[:1], conditions, BY_ID, FakeLLM([answer(rec("P1"))]), set(), rows, "m1", "aaaa")
    with pytest.raises(score.ScoreError):
        score_all(two_items(), conditions, BY_ID, FakeLLM([]), set(), rows, "m1", "bbbb")


def test_candidate_missing_from_the_catalogue_is_a_score_error_without_ids():
    broken = {k: v for k, v in BY_ID.items() if k != "P2"}
    with pytest.raises(score.ScoreError) as caught:
        score_item(item(), Conditions(), broken, FakeLLM([]), set())
    assert "P2" not in str(caught.value) and "1" in str(caught.value)


def test_main_conditions_always_use_the_default_model(exam_env, capsys):
    plan([answer(rec("P1")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["extract_model"] == "base" and out["model"] == "m1"
    saved = [json.loads(line) for line in (exam_env / "dev.conditions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert saved and all(row["model"] == "base" and row["exam"] for row in saved)
    plan([answer(rec("P1")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "after", "--model", "m2"]) == 0
    assert FakeOllama.made[0].calls == []   # 추출 모델은 다시 부르지 않았다
    assert FakeOllama.made[1].model == "m2" and len(FakeOllama.made[1].calls) == 2


def test_main_refuses_when_the_exam_file_changed(exam_env, capsys):
    plan([answer(rec("P1")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    capsys.readouterr()
    save_items(exam_env / "dev.jsonl", [item("i1", question="바뀐 질문"), two_items()[1]])
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 1
    assert capsys.readouterr().out == ""


def test_main_corrupt_exam_file_reports_no_record_content(exam_env, capsys):
    (exam_env / "dev.jsonl").write_text('{"item_id": "비밀질문", "question": 5}\n', encoding="utf-8")
    assert score.main(["--set", "dev", "--name", "before"]) == 1
    err = capsys.readouterr().err
    assert "dev.jsonl" in err and "비밀질문" not in err


# ---- 나중에 다시 계산할 수 있게 남기는 것 ----

def test_row_keeps_exactly_what_was_selected():
    bad = "원문에 전혀 없는 인용구입니다 아무리 봐도"
    row = run(FakeLLM([answer(rec("P1"), rec("Z-9", bad))]))
    assert [r.model_dump() for r in row.selected] == [rec("P1"), rec("Z-9", bad)]   # 검증 전 그대로
    assert run(FakeLLM(["깨진 답"])).selected == []


def test_code_fingerprint_covers_the_listed_files_in_order():
    root = Path(score.__file__).parent.parent
    names = ["agents/llm.py", "agents/recommender.py", "agents/extractor.py", "core/models.py",
             "rules/fact_check.py", "rules/suitability.py", "eval/exam.py", "eval/score.py"]
    joined = b"".join((root / name).read_bytes().replace(b"\r\n", b"\n") for name in names)
    assert score.code_fingerprint() == hashlib.sha256(joined).hexdigest()[:16]


def test_code_fingerprint_ignores_line_endings_but_not_content(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "REPO", tmp_path)
    monkeypatch.setattr(score, "CODE_FILES", ("a.py", "b.py"))
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b.py").write_bytes(b"y = 2\n")
    first = score.code_fingerprint()
    (tmp_path / "a.py").write_bytes(b"x = 1\r\n")
    assert score.code_fingerprint() == first
    (tmp_path / "b.py").write_bytes(b"y = 3\n")
    assert score.code_fingerprint() != first


def test_main_refuses_rows_from_other_code_but_reuses_conditions(exam_env, capsys, monkeypatch):
    plan([answer(rec("P1")), answer(rec("P3"))])
    monkeypatch.setattr(score, "code_fingerprint", lambda: "code-one")
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    assert json.loads(capsys.readouterr().out)["code"] == "code-one"
    saved = [json.loads(line) for line in (exam_env / "dev.before.rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["code"] for row in saved] == ["code-one"] * 2 and saved[0]["selected"] == [rec("P1")]
    monkeypatch.setattr(score, "code_fingerprint", lambda: "code-two")
    FakeOllama.made = []
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "코드" in captured.err
    assert all(llm.calls == [] for llm in FakeOllama.made)
    plan([answer(rec("P1")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "after", "--model", "m1"]) == 0
    assert FakeOllama.made[0].calls == []   # 조건은 코드가 바뀌어도 다시 쓴다


def file_hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def test_main_summary_names_the_inputs_and_hides_the_selection(exam_env, capsys):
    plan([answer(rec("P1")), answer(rec("P3"))])
    assert score.main(["--set", "dev", "--name", "before", "--model", "m1"]) == 0
    printed = capsys.readouterr().out
    out = json.loads(printed)
    assert out["code"] == score.code_fingerprint()
    assert out["exam"] == file_hash(exam_env / "dev.jsonl")
    assert out["conditions"] == file_hash(exam_env / "dev.conditions.jsonl")
    assert "selected" not in printed and QUOTE["P1"] not in printed


def test_extract_only_writes_conditions_and_prints_one_line(exam_env, capsys):
    plan([])
    FakeOllama.extract = [{"period_months": 6, "product_type": "채권형"}, "깨진 답"]
    (exam_env / "train.jsonl").unlink()   # 채점하지 않으니 학습용 문제는 읽지 않는다
    assert score.main(["--set", "dev", "--extract-only"]) == 0
    printed = capsys.readouterr().out
    assert len(printed.strip().splitlines()) == 1
    assert json.loads(printed) == {
        "set": "dev", "extract_model": "base", "extract_format_errors": 1, "n": 2,
        "exam": file_hash(exam_env / "dev.jsonl"), "conditions": file_hash(exam_env / "dev.conditions.jsonl"),
        "null_counts": {"purpose": 2, "period_months": 1, "amount_won": 2, "product_type": 1,
                        "risk_preference": 2, "all_three_null": 1}}
    assert len(FakeOllama.made) == 1
    assert list(exam_env.glob("*.rows.jsonl")) == []


def test_extract_only_reports_a_broken_exam_file(exam_env, capsys):
    (exam_env / "dev.jsonl").write_text("깨진 줄\n", encoding="utf-8")
    assert score.main(["--set", "dev", "--extract-only"]) == 1
    assert capsys.readouterr().out == ""


def test_name_is_required_only_when_scoring(exam_env, capsys):
    with pytest.raises(SystemExit):
        score.main(["--set", "dev"])
    assert "--name" in capsys.readouterr().err


def test_empty_selection_counts_rows_that_picked_nothing_without_a_format_error():
    rows = [make_row("a", picked=0), make_row("b", picked=0, format_error=True), make_row("c")]
    assert summarize(rows)["counts"]["empty_selection"] == 1
