"""AI Hub 데이터 폴더의 '구조'만 출력한다. 실제 값(레코드 내용)은 출력하지 않는다.

사용법 (본인 PC에서):
    python inspect_schema.py <데이터 폴더 경로>

출력:
- 파일 종류별 개수
- 필드 이름, 타입, 값이 채워진 비율, 글자 수 평균
- 값 종류가 10개 이하이고 짧은 필드(업종, 위험등급, 투자성향 같은 것)만 값 목록과 개수

이 출력은 집계라서 Claude에게 붙여 넣어도 된다.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

MAX_FILES_PER_KIND = 2000   # 종류별로 읽을 최대 파일 수
MAX_ROWS = 50000            # 종류별로 읽을 최대 레코드 수
LOW_CARD = 10               # 값 목록을 보여 줄 최대 종류 수
SHORT = 20                  # 값 목록을 보여 줄 최대 글자 수


def records_from_json(path):
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # JSON Lines
        for line in text.splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)
        return
    if isinstance(data, list):
        yield from (d for d in data if isinstance(d, dict))
    elif isinstance(data, dict):
        # {"data": [...]} 같은 감싼 형태도 펼친다
        lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if len(lists) == 1 and len(data) <= 3:
            yield from lists[0]
        else:
            yield data


def records_from_csv(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                yield from csv.DictReader(f)
            return
        except UnicodeDecodeError:
            continue


def flatten(rec, prefix=""):
    for k, v in rec.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flatten(v, key + ".")
        else:
            yield key, v


def type_name(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, list):
        return "array"
    return "string"


def is_empty(v):
    return v is None or v == "" or v == [] or (isinstance(v, str) and not v.strip())


def summarize(kind, files):
    n = 0
    types = defaultdict(Counter)
    filled = Counter()
    lengths = defaultdict(list)
    values = defaultdict(Counter)
    reader = records_from_json if kind == "json" else records_from_csv
    errors = 0
    for path in files[:MAX_FILES_PER_KIND]:
        try:
            for rec in reader(path):
                n += 1
                for k, v in flatten(rec):
                    types[k][type_name(v)] += 1
                    if not is_empty(v):
                        filled[k] += 1
                        s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                        lengths[k].append(len(s))
                        if len(values[k]) <= LOW_CARD and len(s) <= SHORT:
                            values[k][s] += 1
                        elif len(s) > SHORT:
                            values[k][None] += 1  # 긴 값이 있으면 목록을 보여 주지 않는다
                if n >= MAX_ROWS:
                    break
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"  (읽기 실패: {path.name}: {type(e).__name__})")
        if n >= MAX_ROWS:
            break

    print(f"\n## {kind} 파일 {len(files)}개 (읽은 파일 {min(len(files), MAX_FILES_PER_KIND)}개, 레코드 {n}건, 실패 {errors}개)")
    print(f"{'필드':<30} {'타입':<14} {'채움%':>6} {'평균글자':>8}  값 목록(종류 {LOW_CARD}개 이하·짧은 값만)")
    for k in types:
        t = "/".join(types[k])
        pct = 100 * filled[k] / n if n else 0
        avg = sum(lengths[k]) / len(lengths[k]) if lengths[k] else 0
        vals = values[k]
        show = ""
        # 값마다 5번 이상 나올 때만 보여 준다 (상품명 같은 개별 값이 새지 않게)
        if vals and None not in vals and len(vals) <= LOW_CARD and min(vals.values()) >= 5:
            show = ", ".join(f"{v}({c})" for v, c in vals.most_common())
        print(f"{k:<30} {t:<14} {pct:>5.0f}% {avg:>8.0f}  {show}")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    root = Path(sys.argv[1])
    groups = defaultdict(list)
    other = Counter()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in (".json", ".jsonl"):
            groups[("json", p.parent.relative_to(root).as_posix())].append(p)
        elif ext == ".csv":
            groups[("csv", p.parent.relative_to(root).as_posix())].append(p)
        else:
            other[ext or "(확장자 없음)"] += 1

    print(f"# 폴더: {root.name}")
    if other:
        print("기타 파일:", ", ".join(f"{e} {c}개" for e, c in other.most_common()))
    for (kind, folder), files in sorted(groups.items()):
        print(f"\n### 폴더 {folder or '.'}")
        summarize(kind, sorted(files))


if __name__ == "__main__":
    main()
