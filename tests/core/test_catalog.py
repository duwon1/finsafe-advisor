import json

import pytest

from core.catalog import aihub_data_dir, fund_family, load_aihub_securities, normalize_name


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


def test_every_other_field_is_kept_as_written(tmp_path):
    """답하는 모델이 상품 자료를 전부 읽게 한다. 빈 칸은 담지 않는다."""
    write(tmp_path, "a", "증권_01_칸이 많은 펀드", {**SEC, "maturity_type": "3년", "liquidity_conditions": "중도해지 가능", "payment_type": "일시납",
                                            "loss_rate": "최대 100%", "tax_type": "무", "income_rate": "-3.2% (기준 6개월)"})
    write(tmp_path, "b", "증권_01_빈 칸이 있는 펀드", {**SEC, "maturity_type": " "})
    full, empty = sorted(load_aihub_securities(tmp_path), key=lambda p: -len(p.details))
    assert full.details == {"만기": "3년", "중도해지": "중도해지 가능", "돈 넣는 방식": "일시납 (일시납은 처음에 한 번에 넣기, 추가납입은 나중에 더 넣기)",
                            "최대 손실률": "최대 100%", "세금 혜택 유무": "무", "지난 수익률": "-3.2% (기준 6개월)"}
    assert empty.details == {}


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


@pytest.mark.parametrize("marked", [
    "가짜 펀드(C-e)", "가짜 펀드(C1)", "가짜 펀드(Cpe(퇴직연금))", "가짜 펀드(C-P2(퇴직연금))",
    "가짜 펀드(S(P)2)", "가짜 펀드(클래스(C-e))", "가짜 펀드((C-Pe))", "가짜 펀드(c)",
    "가짜 펀드(PRS)", "가짜 펀드(수수료미징구-온라인-퇴직연금(C-P2e))", "가짜 펀드(오프라인(A))",
    "가짜 펀드(디폴트옵션)", "가짜 펀드 종류A", "가짜 펀드 ClassA",
])
def test_class_marker_shapes_are_removed(marked):
    assert fund_family(marked) == fund_family("가짜 펀드")


def test_bare_marker_after_bracket_is_removed():
    assert fund_family("가짜 펀드[채권]C-Pe") == fund_family("가짜 펀드[채권]")


@pytest.mark.parametrize("a, b", [
    ("가짜 펀드 H C-e", "가짜 펀드 C-e"),
    ("가짜 펀드(H-A)", "가짜 펀드(UH-A)"),
    ("가짜 펀드 H-A", "가짜 펀드 UH-A"),
    ("가짜 TDF2030 A", "가짜 TDF2040 A"),
    ("가짜 펀드(주식)", "가짜 펀드(채권)"),
    ("가짜 펀드(PAM모투자)(주식)", "가짜 펀드(주식)"),
])
def test_hedge_and_unrelated_parentheses_stay_apart(a, b):
    assert fund_family(a) != fund_family(b)


@pytest.mark.parametrize("a, b", [
    ("가짜 TDF2030 A", "가짜 TDF2030(C-P2(퇴직연금))"),
    ("가짜 펀드(H)(C-e)", "가짜 펀드(H)(수수료미징구-온라인(C-e))"),
])
def test_nested_and_bare_markers_group_together(a, b):
    assert fund_family(a) == fund_family(b)


@pytest.mark.parametrize("name", ["가짜 펀드((C-e)", "가짜 펀드(C-e))", "(", ")", ""])
def test_unbalanced_names_do_not_raise(name):
    fund_family(name)
