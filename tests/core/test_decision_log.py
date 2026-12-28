from core.decision_log import STEP_SUITABILITY, DecisionLog, load_log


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
