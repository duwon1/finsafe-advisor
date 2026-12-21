import json

from eval.labels import load_labels

TYPE_DIR = "VL_1.CoT_1.증권_02.투자성향_및_조건기반형"
OTHER_DIR = "VL_1.CoT_1.증권_01.고객특성_강조형"


def write(root, folder, stem, question, product_names):
    d = root / "Validation" / "02.라벨링데이터" / folder
    d.mkdir(parents=True, exist_ok=True)
    record = {"question": question, "product_names": product_names}
    (d / f"{stem}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8-sig")


def test_reads_only_risk_type_folder_and_picks_first_risk_word(tmp_path):
    write(tmp_path, TYPE_DIR, "증권_02_00001", "저는 적극투자형이고 안정형 상품도 봅니다", ["A", "B"])
    write(tmp_path, OTHER_DIR, "증권_01_00001", "다른 유형 질문", ["C"])
    labels = load_labels(tmp_path, "Validation")
    assert len(labels) == 1
    assert labels[0].risk_type == "적극투자형"
    assert labels[0].gold_names == ["A", "B"]


def test_no_risk_word_gives_none(tmp_path):
    write(tmp_path, TYPE_DIR, "증권_02_00001", "채권 상품을 알려 주세요", ["A"])
    assert load_labels(tmp_path, "Validation")[0].risk_type is None


def test_product_names_string_is_decoded_or_wrapped(tmp_path):
    write(tmp_path, TYPE_DIR, "증권_02_00001", "질문 하나", '["A", "B"]')
    write(tmp_path, TYPE_DIR, "증권_02_00002", "질문 둘", "A")
    labels = load_labels(tmp_path, "Validation")
    assert [x.gold_names for x in labels] == [["A", "B"], ["A"]]


def test_spaced_risk_words_are_found(tmp_path):
    write(tmp_path, TYPE_DIR, "증권_02_00001", "저는 안정 추구형 고객입니다", ["A"])
    write(tmp_path, TYPE_DIR, "증권_02_00002", "저는 위험 중립형 고객입니다", ["A"])
    assert [x.risk_type for x in load_labels(tmp_path, "Validation")] == ["안정추구형", "위험중립형"]
