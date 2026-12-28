"""사이트가 쓰는 묶음이 한쪽으로만 부르는지. core ← rules ← search ← agents ← app 이고, 채점과 학습 도구는 사이트가 부르지 않는다."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MAY_USE = {"core": set(), "rules": {"core"}, "search": {"core", "rules"}, "agents": {"core", "rules", "search"}, "app": {"core", "rules", "search", "agents"}}
OURS = {*MAY_USE, "eval", "finetune", "tools"}


def used(file: Path) -> set[str]:
    nodes = list(ast.walk(ast.parse(file.read_text(encoding="utf-8"))))
    names = [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names] + [n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module and not n.level]
    return {name.split(".")[0] for name in names} & OURS


@pytest.mark.parametrize("package", MAY_USE)
def test_a_package_only_uses_the_ones_below_it(package):
    files = list((ROOT / package).rglob("*.py"))
    wrong = {f.relative_to(ROOT).as_posix(): sorted(used(f) - MAY_USE[package] - {package}) for f in files}
    assert files and not {name: extra for name, extra in wrong.items() if extra}
