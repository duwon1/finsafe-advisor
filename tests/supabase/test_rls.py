"""데이터베이스의 "내 줄만" 규칙. 진짜 PostgreSQL(PGlite)이 있어야 돈다.

  npm install --prefix 폴더 @electric-sql/pglite
  PGLITE_DIR=폴더 python -m pytest tests/supabase
"""
import os
import subprocess
from pathlib import Path

import pytest

HOME = os.environ.get("PGLITE_DIR")


def run(*flags):
    done = subprocess.run(["node", str(Path(__file__).with_name("rls.mjs")), HOME, *flags], capture_output=True, text=True, encoding="utf-8")
    return done.returncode, done.stdout + done.stderr


@pytest.mark.skipif(not HOME, reason="PGLITE_DIR이 있을 때만 실행")
def test_members_reach_only_their_own_rows():
    code, out = run()
    assert code == 0, out


@pytest.mark.skipif(not HOME, reason="PGLITE_DIR이 있을 때만 실행")
def test_the_check_itself_notices_missing_rules():
    code, out = run("--no-rules")
    assert code == 1 and "실패 talks: 자기 줄만 보인다" in out
