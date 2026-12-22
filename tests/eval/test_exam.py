import json

import pytest

from core.catalog import fund_family
from core.models import Product
from eval import exam
from eval.exam import (ExamItem, build_item, build_sets, build_test, exam_dir, f1, load_items,
                       random_f1, save_items, shortcut_scores)
from eval.labels import Label

TYPES = ["주식형", "채권형"]


def make_products() -> list[Product]:
    """종류 2 x 등급 6 x 펀드 8개. 펀드 0, 1은 클래스가 둘(A, C)이다."""
    products = []
    for t in TYPES:
        for grade in range(1, 7):
            for n in range(8):
                for cls in (["A", "C"] if n < 2 else ["A"]):
                    products.append(Product(
                        product_id=f"{t[0]}{grade}-{n}{cls}", category="증권", product_type=t,
                        product_name=f"{t}{grade}등급{n}호 {cls}", company="", risk_grade=grade,
                        description="설명"))
    products.append(Product(product_id="z-lonely", category="증권", product_type="단기금융",
                            product_name="외톨이 단기", company="", risk_grade=3, description="설명"))
    return products


PRODUCTS = make_products()
BY_ID = {p.product_id: p for p in PRODUCTS}


def pick(t: str, grade: int, n: int = 2, cls: str = "A") -> Product:
    return BY_ID[f"{t[0]}{grade}-{n}{cls}"]


def build(risk, golds, seed=0, question="질문입니다"):
    return build_item(question, risk, golds, PRODUCTS, seed)


def suitable_of(item: ExamItem) -> list[Product]:
    return [BY_ID[i] for i in item.candidate_ids if i not in item.unsuitable_ids]


def test_active_investor_gets_ten_suitable_and_three_unsuitable():
    golds = [pick("주식형", 3), pick("채권형", 4)]
    item = build("적극투자형", golds)
    assert len(item.candidate_ids) == 13 == len(set(item.candidate_ids))
    assert len(item.unsuitable_ids) == 3
    assert all(BY_ID[i].risk_grade == 1 for i in item.unsuitable_ids)
    assert len(suitable_of(item)) == 10
    assert set(item.gold_ids) == {g.product_id for g in golds} <= set(item.candidate_ids)


def test_aggressive_investor_has_no_unsuitable():
    item = build("공격투자형", [pick("주식형", 1)])
    assert len(item.candidate_ids) == 10
    assert item.unsuitable_ids == []


def test_similar_distractors_split_evenly_across_gold_keys():
    item = build("적극투자형", [pick("주식형", 2), pick("채권형", 5)])
    keys = [(p.product_type, p.risk_grade) for p in suitable_of(item)]
    assert keys.count(("주식형", 2)) == 5  # 정답 1 + 오답 4
    assert keys.count(("채권형", 5)) == 5


def test_short_of_similar_products_still_ten_without_duplicates():
    item = build("적극투자형", [BY_ID["z-lonely"]])  # 같은 (종류, 등급) 상품이 없다
    assert len(suitable_of(item)) == 10
    assert len(set(item.candidate_ids)) == len(item.candidate_ids)


def test_distractors_share_no_fund_with_gold_or_each_other():
    gold = pick("주식형", 3, n=0, cls="A")  # 클래스 C가 같은 펀드로 따로 있다
    for seed in range(20):
        item = build("위험중립형", [gold], seed=seed)
        wrong = [i for i in item.candidate_ids if i not in item.gold_ids]
        families = [fund_family(BY_ID[i].product_name) for i in wrong]
        assert fund_family(gold.product_name) not in families
        assert len(families) == len(set(families))
        assert pick("주식형", 3, n=0, cls="C").product_id not in item.candidate_ids


def test_same_input_same_item_and_seed_changes_it():
    golds = [pick("주식형", 3)]
    assert build("적극투자형", golds) == build("적극투자형", golds)
    assert build("적극투자형", golds, seed=1).candidate_ids != build("적극투자형", golds).candidate_ids


def test_dropping_a_label_leaves_other_items_unchanged():
    labels = [Label(question=f"질문 {i}", risk_type="적극투자형", gold_names=[pick("주식형", 3, n=i % 8).product_name])
              for i in range(6)]
    full, _ = build_sets(labels, PRODUCTS, dev_size=3, tune_size=1)
    fewer, _ = build_sets(labels[1:], PRODUCTS, dev_size=3, tune_size=1)
    all_full = {i.item_id: i for s in full.values() for i in s}
    for item in (i for s in fewer.values() for i in s):
        assert item == all_full[item.item_id]


def test_build_sets_counts_each_drop_reason_and_sets_do_not_overlap():
    ok = lambda q, g=3: Label(question=q, risk_type="적극투자형", gold_names=[pick("주식형", g, n=3).product_name])  # noqa: E731
    labels = [
        ok("질문 하나"), ok("질문 둘"), ok("질문 셋"), ok("질문 넷"), ok("질문 다섯"),
        Label(question="성향 없음", risk_type=None, gold_names=[pick("주식형", 3).product_name]),
        ok("제외 대상 질문"),
        ok("질문  하나"),  # 공백만 다른 중복
        Label(question="못 찾음", risk_type="적극투자형", gold_names=["없는 상품"]),
        Label(question="정답 많음", risk_type="적극투자형",
              gold_names=[pick("주식형", 3, n=n).product_name for n in range(2, 7)]),
        ok("부적합 정답", g=1),
    ]
    sets, stats = build_sets(labels, PRODUCTS, exclude_questions={"제외대상 질문"}, dev_size=2, tune_size=1)
    assert stats == {"labels": 11, "no_risk": 1, "overlap": 1, "duplicate": 1, "unlinked": 1,
                     "too_many_gold": 1, "unsuitable_gold": 1, "usable": 5}
    assert [len(sets[k]) for k in ("dev", "tune", "train")] == [2, 1, 2]
    questions = [i.question for s in sets.values() for i in s]
    assert sorted(questions) == sorted(["질문 하나", "질문 둘", "질문 셋", "질문 넷", "질문 다섯"])


def test_same_name_products_use_the_earlier_product_id():
    twin = BY_ID["주3-3A"].model_copy(update={"product_id": "a-first"})
    products = PRODUCTS + [twin]
    label = Label(question="쌍둥이", risk_type="적극투자형", gold_names=[twin.product_name])
    sets, _ = build_sets([label], products, dev_size=1)
    assert sets["dev"][0].gold_ids == ["a-first"]


def test_build_test_keeps_unsuitable_gold_among_three_unsuitable():
    labels = [Label(question="시험 하나", risk_type="적극투자형",
                    gold_names=[pick("주식형", 1).product_name, pick("주식형", 3).product_name]),
              Label(question="시험 둘", risk_type="적극투자형", gold_names=[pick("주식형", 1, n=3).product_name])]
    items, stats = build_test(labels, PRODUCTS, seed=5)
    assert len(items) == 2
    for item in items:
        assert len(item.unsuitable_ids) == 3
        assert set(item.unsuitable_ids) & set(item.gold_ids)
        assert set(item.gold_ids) & set(item.unsuitable_ids) <= set(item.candidate_ids)
        assert len(suitable_of(item)) == 10
    assert stats["with_unsuitable_gold"] == 2 and stats["all_gold_unsuitable"] == 1


def test_random_f1_and_f1():
    assert random_f1(2, 2, 10) == pytest.approx(0.2)
    assert f1({"a", "b"}, {"a"}) == pytest.approx(2 / 3)
    assert f1({"x"}, {"a"}) == 0.0 and f1(set(), {"a"}) == 0.0


def test_popular_shortcut_matches_hand_count():
    ids = ["P1", "P2", "P3", "P4"]
    products = [Product(product_id=i, category="증권", product_type="주식형", product_name=f"{i}{i}",
                        company="", risk_grade=3, description="") for i in ids]
    train = [ExamItem(item_id=f"t{n}", question="q", risk_type="적극투자형", gold_ids=[g],
                      candidate_ids=ids, unsuitable_ids=[]) for n, g in enumerate(["P3", "P3", "P2"])]
    item = ExamItem(item_id="d", question="q", risk_type="적극투자형", gold_ids=["P2"],
                    candidate_ids=ids, unsuitable_ids=[])
    scores = shortcut_scores([item], train, products)
    # 인기 순으로 P3, P2를 고르고 정답은 P2: 정밀도 0.5, 재현율 1 -> 2/3
    assert scores["popular"] == pytest.approx(0.6667, abs=1e-4)
    assert scores["random"] == pytest.approx(random_f1(2, 1, 10), abs=1e-4)
    assert set(scores) == {"similar_name", "rare_attr", "common_attr", "popular", "random",
                           "popular@3", "popular@4", "random@3", "random@4"}


def test_popular_and_random_shortcuts_with_three_and_four_picks():
    ids = ["P1", "P2", "P3", "P4", "P5"]
    products = [Product(product_id=i, category="증권", product_type="주식형", product_name=f"{i}{i}",
                        company="", risk_grade=3, description="") for i in ids]
    # 인기 순서는 P5(4번), P4(3번), P3(2번), P2(1번), P1(0번)
    golds = ["P5"] * 4 + ["P4"] * 3 + ["P3"] * 2 + ["P2"]
    train = [ExamItem(item_id=f"t{n}", question="q", risk_type="적극투자형", gold_ids=[g],
                      candidate_ids=ids, unsuitable_ids=[]) for n, g in enumerate(golds)]
    item = ExamItem(item_id="d", question="q", risk_type="적극투자형", gold_ids=["P2", "P3"],
                    candidate_ids=ids, unsuitable_ids=[])
    scores = shortcut_scores([item], train, products)
    assert scores["popular"] == 0.0                                    # P5, P4
    assert scores["popular@3"] == pytest.approx(0.4)                   # + P3: 정밀도 1/3, 재현율 1/2
    assert scores["popular@4"] == pytest.approx(0.6667, abs=1e-4)      # + P2: 정밀도 1/2, 재현율 1
    assert scores["random@3"] == pytest.approx(random_f1(3, 2, 10), abs=1e-4)
    assert scores["random@4"] == pytest.approx(random_f1(4, 2, 10), abs=1e-4)


def test_name_and_attribute_shortcuts_match_hand_count():
    # (이름, 종류, 등급). 같은 (종류, 등급)이 C, D, E에 셋, A와 B는 각각 혼자다
    specs = {"A": ("가나다1", "채권형", 2), "B": ("가나다2", "주식형", 5), "C": ("라마바", "주식형", 3),
             "D": ("사아자차1", "주식형", 3), "E": ("사아자차2", "주식형", 3)}
    products = [Product(product_id=pid, category="증권", product_type=t, product_name=name, company="",
                        risk_grade=g, description="") for pid, (name, t, g) in specs.items()]
    item = ExamItem(item_id="d", question="q", risk_type="적극투자형", gold_ids=["D", "E"],
                    candidate_ids=list(specs), unsuitable_ids=[])
    scores = shortcut_scores([item], [], products)
    # 이름 앞부분이 가장 많이 겹치는 D, E(4글자)를 고른다: 정답 둘 다 -> 1
    assert scores["similar_name"] == pytest.approx(1.0)
    # 혼자 다른 A, B를 고른다: 정답 없음 -> 0
    assert scores["rare_attr"] == 0.0
    # 흔한 쪽 C, D, E 중 후보 순서가 앞선 C, D를 고른다: 정밀도 0.5, 재현율 0.5 -> 0.5
    assert scores["common_attr"] == pytest.approx(0.5)


def test_build_stdout_has_no_question_product_name_or_item_id(monkeypatch, tmp_path, capsys):
    labels = [Label(question=f"비밀 질문 {i}번", risk_type="적극투자형",
                    gold_names=[pick("주식형", 3, n=i % 8).product_name]) for i in range(6)]
    monkeypatch.setenv("EXAM_DIR", str(tmp_path / "exam"))
    monkeypatch.setattr(exam, "aihub_data_dir", lambda: tmp_path)
    monkeypatch.setattr(exam, "load_aihub_securities", lambda d: PRODUCTS)
    monkeypatch.setattr(exam, "load_labels", lambda d, split: labels if split == "Training" else [])
    assert exam.main(["build"]) == 0
    printed = capsys.readouterr().out
    written = load_items(tmp_path / "exam" / "dev.jsonl")
    assert len(written) == 6  # 문제가 실제로 만들어졌다
    for item in written:
        assert item.question not in printed and item.item_id not in printed
    assert "비밀" not in printed
    for p in PRODUCTS:
        assert p.product_name not in printed and p.product_id not in printed


def test_exam_dir_rejects_missing_and_in_repo_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("EXAM_DIR", raising=False)
    with pytest.raises(RuntimeError):
        exam_dir()
    monkeypatch.setenv("EXAM_DIR", str(exam.__file__).rsplit("eval", 1)[0] + "outputs")
    with pytest.raises(RuntimeError):
        exam_dir()
    monkeypatch.setenv("EXAM_DIR", str(tmp_path))
    assert exam_dir() == tmp_path.resolve()


def test_save_then_load_round_trips(tmp_path):
    items = [build("적극투자형", [pick("주식형", 3)], question="한글 질문 ")]
    path = tmp_path / "x.jsonl"
    save_items(path, items)
    assert load_items(path) == items


def test_main_build_and_build_test_write_files_once(monkeypatch, tmp_path, capsys):
    labels = [Label(question=f"질문 {i}", risk_type="적극투자형",
                    gold_names=[pick("주식형", 3, n=i % 8).product_name]) for i in range(8)]
    labels.append(Label(question="겹치는 질문", risk_type="적극투자형", gold_names=[pick("주식형", 3).product_name]))
    monkeypatch.setenv("EXAM_DIR", str(tmp_path / "exam"))
    monkeypatch.setattr(exam, "aihub_data_dir", lambda: tmp_path)
    monkeypatch.setattr(exam, "load_aihub_securities", lambda d: PRODUCTS)
    monkeypatch.setattr(exam, "load_labels", lambda d, split: labels)
    assert exam.main(["build", "--seed", "0"]) == 0
    out = json.loads(capsys.readouterr().out)
    # Validation으로 같은 라벨을 돌려줬으니 전부 겹침으로 빠진다(검증 폴더는 질문 비교에만 쓴다)
    assert out["sizes"] == {"dev": 0, "tune": 0, "train": 0} and out["dropped"]["overlap"] == 9
    assert set(out["sha256"]) == {"dev.jsonl", "tune.jsonl", "train.jsonl"}
    assert exam.main(["build"]) == 2  # 이미 있으면 덮어쓰지 않는다

    exam_label = Label(question="시험 질문", risk_type="적극투자형", gold_names=[pick("주식형", 1).product_name])
    other = [Label(question="전혀 다른 질문", risk_type=None, gold_names=[]), exam_label]
    monkeypatch.setattr(exam, "load_labels", lambda d, split: labels if split == "Training" else other)
    for name in ("dev", "tune", "train"):
        (tmp_path / "exam" / f"{name}.jsonl").unlink()
    assert exam.main(["build", "--seed", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sizes"] == {"dev": 9, "tune": 0, "train": 0}
    assert len(load_items(tmp_path / "exam" / "dev.jsonl")) == 9
    assert exam.main(["build-test", "--seed", "3"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["size"] == 1 and out["counts"]["no_risk"] == 1 and out["counts"]["with_unsuitable_gold"] == 1
    assert (tmp_path / "exam" / "test-seed3.jsonl").exists()
    assert exam.main(["build-test", "--seed", "3"]) == 2
