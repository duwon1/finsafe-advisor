"""학습 자료를 만들고 점검한다: python -m finetune.build judge-check | generate | top-up | finalize | audit

지금 모델에게 정답 상품만 보여 주고 권하는 이유를 쓰게 한 뒤(generate), 엄격한 규칙을 통과한 이유만 남긴다(finalize).
top-up은 규칙과 심판을 거친 이유가 모자란 상품만 골라 이유를 더 쓰게 한다(extra.jsonl).
모델이 쓴 원본은 raw.jsonl에 그대로 두어, 규칙이 바뀌어도 모델을 다시 부르지 않고 finalize만 다시 돌린다.
밤새 도는 일이라 문항마다 파일에 덧붙이고, 다시 돌리면 끝난 문항은 건너뛴다. 화면에는 집계만 찍는다.
"""
import argparse
import hashlib
import json
import os
import queue
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from statistics import median
from typing import TypeVar

import httpx
from ollama import Client, ResponseError
from pydantic import BaseModel, Field, ValidationError, create_model

from agents.extractor import condition_numbers
from agents.llm import LLM, NUM_CTX, NUM_PREDICT, LLMOutputError, OllamaLLM
from agents.recommender import DESCRIPTION_LIMIT, RECOMMEND_SYSTEM_PROMPT, RecommenderOutput
from core.catalog import aihub_data_dir, load_aihub_securities, normalize_name
from core.models import Conditions, Product, Reason, Recommendation, RiskType
from eval.exam import ExamItem, exam_dir
from eval.labels import load_labels
from eval.score import REPO, CondRow, ScoreError, _append, _file_hash, _load, _load_exam, read_jsonl
from finetune.sft import SftExample, exam_user_prompt, format_answer, reason_key, reason_problem, render_prompt
from rules.fact_check import find_quote
from rules.suitability import check_suitability, is_suitable

T = TypeVar("T")
R = TypeVar("R")
SETS = ("train", "tune")
CODE_FILES = ("finetune/sft.py", "finetune/build.py")
RETRY_TEMPERATURE = 0.3
MAX_REASONS = 3
WANTED_REASONS = 2         # top-up은 상품마다 이만큼 남을 때까지 더 쓰게 한다
TOPUP_TEMPERATURE = 0.7    # 이미 쓴 이유와 다른 이유가 나와야 한다
TOPUP_ROUNDS = 3
MIN_TRAIN = 1200       # 학습 문항이 이보다 적으면 멈추고 원인을 본다
MIN_TUNE = 66          # 저장본의 오차를 견주는 데만 쓴다. 남아야 하는 비율을 학습용(1200/1813)과 같게 잡았다
REVIEW_COUNT = 10
PROGRESS_EVERY = 50
MAX_WORKERS = 8
# 서버가 잠깐 끊기거나 모델이 죽었을 때. 다시 부르면 될 수 있다
SERVER_ERRORS = (httpx.TransportError, ConnectionError, ResponseError, json.JSONDecodeError)
REQUEST_TIMEOUT = 300      # 초. 답이 없는 서버를 밤새 기다리지 않는다
RETRY_WAITS = (5, 30)      # 초. 모두 세 번 부른다
MAX_FAILED_IN_A_ROW = 5    # 이만큼 잇달아 실패하면 서버가 꺼진 것으로 본다
MAX_NOT_MADE = 10          # 끝내 실패한 문항은 묶음마다 이만큼까지만 빼고 넘어간다
JUDGE_MIN_RIGHT = 17   # 20쌍 중 이만큼 맞히고
JUDGE_MIN_CAUGHT = 8   # 엉뚱한 10쌍 중 이만큼 잡아야 심판을 쓴다

REASON_SYSTEM_PROMPT = (
    "당신은 금융 상담 보조 도구입니다. 아래 상품은 모두 이 고객에게 권하기로 이미 정해졌습니다. "
    "상품마다 권하는 이유를 쓰세요.\n"
    "- 모든 상품을 하나도 빠뜨리지 말고, 주어진 순서대로 쓰세요.\n"
    "- 상품마다 reasons에 이유를 2~3개 쓰세요.\n"
    "- text는 고객의 상황(목적, 기간, 금액, 투자성향)과 상품의 특징을 이어서 자기 말로 쓴 한 문장입니다. "
    "상품 설명을 그대로 옮기지 마세요.\n"
    "- quote에는 그 이유를 뒷받침하는 구절을 상품 설명에서 글자 그대로 베껴 쓰세요.\n"
    "- 원금 보장, 확정 수익 같은 단정 표현을 쓰지 마세요.\n"
    "- 숫자는 상품 설명에 적힌 그대로 쓰세요.\n"
    "JSON으로만 답하세요."
)

TOPUP_SYSTEM_PROMPT = REASON_SYSTEM_PROMPT.removesuffix("JSON으로만 답하세요.") + (
    "- 이미 쓴 이유가 있으면 그것과 다른 특징을 고르고, quote도 다른 구절로 고르세요.\n"
    "- \"가장\", \"더\", \"보다\"처럼 다른 상품과 견주는 말을 쓰지 마세요.\n"
    "- 손실이나 원금 비보장 같은 위험 안내는 이유로도 quote로도 쓰지 마세요.\n"
    "JSON으로만 답하세요."
)

JUDGE_SYSTEM_PROMPT = (
    "당신은 금융상품을 권하는 이유를 검사하는 도구입니다. "
    "번호가 붙은 쌍마다 인용이 이유의 주장을 뒷받침하는지 판단하세요.\n"
    "- 이유가 상품에 대해 말한 내용이 인용에 적혀 있거나 인용에서 바로 알 수 있으면 true입니다.\n"
    "- 인용이 다른 사실을 말하면 false입니다. 인용에 없는 내용을 상품의 특징이라고 말하면 false입니다.\n"
    "- 고객의 상황(목적, 기간, 금액, 투자성향)을 말한 부분은 고객 질문이나 조건에 있으면 인정하세요. "
    "고객의 질문이나 조건과 어긋나는 상황을 말하면 false입니다.\n"
    "- 단위를 바꿔 말한 것(36개월과 3년, 3천만 원과 30000000원)은 같은 것으로 보세요.\n"
    "- \"잘 맞습니다\", \"어울립니다\" 같은 맺음말은 상품에 대한 주장이 아닙니다.\n"
    "- verdicts에 번호 순서대로, 쌍의 개수만큼 true나 false를 쓰세요.\n"
    "JSON으로만 답하세요."
)


class Call(BaseModel):
    """모델을 한 번 부른 결과. 규칙으로 거르기 전 그대로다."""
    recommendations: list[Recommendation] = []
    format_error: bool = False


class RawRow(BaseModel):
    item_id: str
    first: Call | None       # 첫 번째 답도 받지 못하고 실패했으면 None
    second: Call | None = None
    failed: bool = False     # 서버 오류로 끝내 못 만든 문항. 다음 generate가 다시 해 본다
    tries: int = 0           # 실패한 문항에 지금까지 해 본 횟수
    exam: str     # 문제 파일의 해시
    model: str
    prompt: str   # 보낸 글(지시문, 질문, 조건, 상품 설명)의 해시
    code: str     # 기록용. 달라도 이어 돈다


class ExtraRow(BaseModel):
    """top-up이 한 번 더 받은 답. 한 문항에 여러 줄일 수 있고, 줄의 순서가 받은 순서다."""
    item_id: str
    call: Call
    exam: str
    model: str
    code: str     # 기록용


class JudgeRow(BaseModel):
    item_id: str
    key: str      # 심판에게 보낸 글과 모델의 해시. 같으면 다시 묻지 않는다
    verdicts: list[bool] | None   # None은 개수나 형식이 틀린 답


class JudgePair(BaseModel):
    text: str
    quote: str
    supported: bool
    kind: str


class JudgeCase(BaseModel):
    question: str
    risk_type: RiskType
    conditions: Conditions
    pairs: list[JudgePair]


@dataclass(frozen=True)
class Job:
    """문항 하나로 이유를 만들고 검사할 때 쓰는 것."""
    item: ExamItem
    conditions: Conditions
    golds: list[str]    # 정답 상품. 후보 목록에 나온 순서
    shown: list[str]    # 학습 프롬프트에 보이는 후보
    numbers: set[str]   # 고객이 말해서 이유에 써도 되는 숫자
    user: str           # 이유를 만들 때 보내는 user 글


@dataclass(frozen=True)
class Data:
    """묶음 하나의 입력. 같은 문제 파일과 모델로 만든 조건인지 확인한 뒤에만 만들어진다."""
    items: list[ExamItem]
    conditions: dict[str, Conditions]
    by_id: dict[str, Product]
    exam: str
    model: str

    def job(self, item: ExamItem) -> Job:
        return _job(item, self.conditions[item.item_id], self.by_id)


class _Progress:
    """PROGRESS_EVERY 문항마다 집계 한 줄을 stderr에 찍는다."""

    def __init__(self, label: str, total: int, done: int):
        self.label, self.total, self.done = label, total, done
        self.made = 0
        self.started = time.monotonic()

    def step(self) -> None:
        self.made += 1
        self.done += 1
        if self.made % PROGRESS_EVERY:
            return
        minutes = (time.monotonic() - self.started) / 60
        left = minutes / self.made * (self.total - self.done)
        print(f"{self.label} {self.done}/{self.total}, {minutes:.1f}분 지남, 약 {left:.0f}분 남음",
              file=sys.stderr, flush=True)


def timed_ollama(temperature: float = 0.0) -> OllamaLLM:
    return OllamaLLM(temperature=temperature, client=Client(timeout=REQUEST_TIMEOUT))


class _PatientLLM:
    """서버 오류면 잠시 기다렸다가 다시 부른다. 끝내 안 되면 그 오류를 그대로 올려 보낸다."""

    def __init__(self, llm: LLM, sleep: Callable[[float], None]):
        self.llm, self.sleep = llm, sleep
        self.model = llm.model

    def chat_json(self, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        for wait in RETRY_WAITS:
            try:
                return self.llm.chat_json(system, user, schema)
            except SERVER_ERRORS:
                self.sleep(wait)
        return self.llm.chat_json(system, user, schema)


class _Failures:
    """이번에 서버 오류로 실패한 문항. 잇달아 실패하면 멈춘다."""

    def __init__(self) -> None:
        self.count = self.in_a_row = 0

    def add(self, error: Exception) -> None:
        self.count += 1
        self.in_a_row += 1
        if self.in_a_row >= MAX_FAILED_IN_A_ROW:
            raise ScoreError(f"문항 {self.in_a_row}개가 잇달아 실패해 멈춥니다. 끝난 문항은 남아 있으니 "
                             f"Ollama가 켜져 있는지 보고 같은 명령으로 이어 돌리세요: {error}") from error
        print(f"서버 오류로 문항 하나를 건너뜁니다: {error}", file=sys.stderr, flush=True)

    def success(self) -> None:
        self.in_a_row = 0


def _in_parallel(work: Callable[[T], R], todo: list[T], workers: int) -> Iterator[tuple[T, R]]:
    """work를 workers개까지 동시에 돌리고, 끝난 차례대로 (할 일, 결과)를 부른 쪽 스레드에 돌려준다.

    미리 줄 세우지 않아서, 부른 쪽이 그만두면 새로 시작하는 일이 없다. 돌던 일은 끝나기를 기다렸다가 버린다.
    """
    left = iter(todo)
    running: dict[Future, T] = {}
    finished: queue.SimpleQueue = queue.SimpleQueue()
    with ThreadPoolExecutor(workers) as pool:
        while True:
            for job in islice(left, workers - len(running)):
                future = pool.submit(work, job)
                running[future] = job
                future.add_done_callback(finished.put)
            if not running:
                return
            try:
                future = finished.get(timeout=1)   # 끝없이 기다리면 Windows에서 Ctrl-C가 듣지 않는다
            except queue.Empty:
                continue
            yield running.pop(future), future.result()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text_hash(*parts: str) -> str:
    return _sha256("\0".join(parts).encode("utf-8"))[:16]


def _code_fingerprint() -> str:
    return _sha256(b"".join((REPO / name).read_bytes().replace(b"\r\n", b"\n") for name in CODE_FILES))[:16]


def _write(path: Path, text: str) -> None:
    """다 쓴 뒤에 이름을 바꿔, 중간에 꺼져도 반쯤 쓴 파일이 남지 않게 한다."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _jsonl(records: list[BaseModel]) -> str:
    return "".join(record.model_dump_json() + "\n" for record in records)


def _sft_dir() -> Path:
    path = exam_dir() / "sft"
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _lock(folder: Path) -> Iterator[None]:
    """generate, top-up, finalize는 한 번에 하나만 돈다. 같은 파일에 둘이 쓰면 줄이 겹친다."""
    path = folder / "build.lock"
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        pid = path.read_text(encoding="utf-8")
        raise ScoreError(f"다른 작업(프로세스 번호 {pid})이 돌고 있습니다. "
                         f"그 작업이 이미 끝났거나 꺼졌으면 이 파일을 지우고 다시 돌리세요: {path}") from None
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


# ---- 입력 ----

def _load_data(name: str, model: str, by_id: dict[str, Product]) -> Data:
    folder = exam_dir()
    items = _load_exam(folder / f"{name}.jsonl")
    exam = _file_hash(folder / f"{name}.jsonl")
    path = folder / f"{name}.conditions.jsonl"
    command = f"python -m eval.score --set {name} --extract-only"
    if not path.exists():
        raise ScoreError(f"{path.name}이 없습니다. 먼저 {command}를 돌리세요")
    conditions = {item_id: row.conditions for item_id, row in _load(path, CondRow, items, model, exam).items()}
    missing = sum(item.item_id not in conditions for item in items)
    if missing:
        raise ScoreError(f"{path.name}에 조건이 없는 문항이 {missing}개 있습니다. {command}를 끝까지 돌리세요")
    return Data(items, conditions, by_id, exam, model)


def _load_products() -> dict[str, Product]:
    return {p.product_id: p for p in load_aihub_securities(aihub_data_dir())}


def _job(item: ExamItem, conditions: Conditions, by_id: dict[str, Product]) -> Job:
    missing = sum(pid not in by_id for pid in item.candidate_ids)
    if missing:
        raise ScoreError(f"문항의 후보 {missing}개가 상품 목록에 없습니다")
    allowed = check_suitability(item.risk_type, [by_id[pid] for pid in item.candidate_ids]).allowed
    shown = [p.product_id for p in allowed]
    golds = [pid for pid in shown if pid in item.gold_ids]
    if not golds or set(golds) != set(item.gold_ids):   # 일부만 가르치면 반쪽짜리 정답이 된다
        raise ScoreError("정답 상품이 권할 수 있는 후보에 모두 들어 있지 않은 문항이 있습니다")
    return Job(item=item, conditions=conditions, golds=golds, shown=shown,
               numbers=condition_numbers(item.question, conditions),
               user=exam_user_prompt(item.model_copy(update={"candidate_ids": golds}), conditions, by_id))


# ---- 만들기 ----

def _load_raw(path: Path, data: Data) -> dict[str, RawRow]:
    """이미 만든 줄. 지금 만들면 달라질 줄이 하나라도 있으면 오류."""
    known = {item.item_id: item for item in data.items}
    found: dict[str, RawRow] = {}
    for row in read_jsonl(path, RawRow):
        if row.exam != data.exam:
            raise ScoreError(f"{path.name}은 다른 문제 파일로 만든 것이라 이어 쓸 수 없습니다")
        if row.model != data.model:
            raise ScoreError(f"{path.name}은 {row.model} 모델로 만든 것입니다. "
                             f"지금 모델은 {data.model}이니 OLLAMA_MODEL을 확인하세요")
        if row.item_id not in known:
            raise ScoreError(f"{path.name}에 문제 파일에 없는 문항이 있습니다")
        if row.item_id in found:
            raise ScoreError(f"{path.name}에 겹치는 문항이 있습니다")
        if row.prompt != _text_hash(REASON_SYSTEM_PROMPT, data.job(known[row.item_id]).user):
            raise ScoreError(f"{path.name}은 다른 지시문, 조건, 상품 설명으로 만든 것이라 이어 쓸 수 없습니다")
        found[row.item_id] = row
    return found


def _load_extra(path: Path, data: Data) -> dict[str, list[Call]]:
    """top-up이 받은 답을 문항별로. 다른 입력으로 만든 줄이 하나라도 있으면 오류."""
    known = {item.item_id for item in data.items}
    found: dict[str, list[Call]] = defaultdict(list)
    for row in read_jsonl(path, ExtraRow):
        if row.exam != data.exam or row.model != data.model or row.item_id not in known:
            raise ScoreError(f"{path.name}은 다른 문제 파일이나 모델로 만든 것이라 이어 쓸 수 없습니다")
        found[row.item_id].append(row.call)
    return found


def _ask(llm: LLM, system: str, user: str) -> Call:
    try:
        output = llm.chat_json(system, user, RecommenderOutput)
    except LLMOutputError:
        return Call(format_error=True)
    return Call(recommendations=output.recommendations)


def accept_reasons(job: Job, calls: list[Call], by_id: dict[str, Product],
                   seen: set[str] | None = None) -> tuple[dict[str, list[Reason]], Counter]:
    """정답 상품마다 규칙을 통과한 이유와, 버린 사유별 개수. 인용은 설명서 원문 구절로 바꾼다.

    seen: 앞 묶음에서 이미 쓴 이유들. 여기서 통과한 이유가 더해진다.
    """
    accepted: dict[str, list[Reason]] = {pid: [] for pid in job.golds}
    rejected: Counter = Counter()
    seen = set() if seen is None else seen
    for recommendation in (r for call in calls for r in call.recommendations):
        if recommendation.product_id not in accepted:
            rejected["정답 아닌 상품"] += len(recommendation.reasons)
            continue
        product = by_id[recommendation.product_id]
        for reason in recommendation.reasons:
            reason = reason.model_copy(update={"text": reason.text.strip()})
            problem = reason_problem(reason, product, job.numbers, job.shown, seen)
            if problem is None:
                # 자료에 실제로 들어갈 인용으로도 통과해야 한다. 아니면 audit에서야 걸린다.
                reason = reason.model_copy(update={"quote": find_quote(reason.quote, product.description)})
                problem = reason_problem(reason, product, job.numbers, job.shown, seen)
            if problem is not None:
                rejected[problem] += 1
                continue
            seen.add(reason_key(reason.text))
            accepted[recommendation.product_id].append(reason)
    return accepted, rejected


def _accept_batches(job: Job, row: RawRow, extra: list[Call],
                    by_id: dict[str, Product]) -> tuple[list[dict[str, list[Reason]]], Counter]:
    """심판에게 따로 묻는 묶음별로 규칙을 통과한 이유. generate의 답이 첫 묶음이고 top-up의 답은 하나가 한 묶음이다.

    묶음을 나누어 두면 이유를 더해도 앞 묶음의 심판 답이 바뀌지 않고, 다시 물을 일도 없다.
    """
    seen: set[str] = set()
    rejected: Counter = Counter()
    batches = []
    for calls in ([call for call in (row.first, row.second) if call], *([call] for call in extra)):
        accepted, problems = accept_reasons(job, calls, by_id, seen)
        batches.append(accepted)
        rejected += problems
    return batches, rejected


def _merge(job: Job, batches: list[dict[str, list[Reason]]]) -> dict[str, list[Reason]]:
    return {pid: [reason for batch in batches for reason in batch[pid]] for pid in job.golds}


def _distinct(reasons: list[Reason]) -> list[Reason]:
    """같은 구절을 근거로 든 이유는 말만 바꾼 것이라 먼저 나온 하나만 남긴다."""
    first: dict[str, Reason] = {}
    for reason in reasons:
        first.setdefault(reason.quote, reason)
    return list(first.values())


def _needs_second(job: Job, first: Call, by_id: dict[str, Product]) -> bool:
    return not all(accept_reasons(job, [first], by_id)[0].values())


def generate(name: str, limit: int | None, workers: int, make_llm: Callable[..., LLM],
             sleep: Callable[[float], None]) -> dict:
    first_llm = _PatientLLM(make_llm(temperature=0.0), sleep)
    retry_llm = _PatientLLM(make_llm(temperature=RETRY_TEMPERATURE), sleep)
    data = _load_data(name, first_llm.model, _load_products())
    path = _sft_dir() / f"{name}.raw.jsonl"
    done = _load_raw(path, data)
    jobs = [data.job(item) for item in data.items[:limit]]   # 잘못된 문항은 모델을 부르기 전에 찾는다

    def is_done(job: Job) -> bool:
        row = done.get(job.item.item_id)   # 규칙이 엄격해지면 저장된 문항에도 두 번째 답이 필요해질 수 있다
        return (row is not None and not row.failed
                and (row.second is not None or not _needs_second(job, row.first, data.by_id)))

    def failed_before(job: Job) -> bool:
        row = done.get(job.item.item_id)
        return row is not None and row.failed

    code = _code_fingerprint()

    def make(job: Job) -> tuple[RawRow, Exception | None]:
        saved = done.get(job.item.item_id)
        first = saved.first if saved else None
        second = failure = None
        try:
            first = first or _ask(first_llm, REASON_SYSTEM_PROMPT, job.user)
            second = _ask(retry_llm, REASON_SYSTEM_PROMPT, job.user) if _needs_second(job, first, data.by_id) else None
        except SERVER_ERRORS as error:
            failure = error
        tries = (saved.tries if saved else 0) + len(RETRY_WAITS) + 1 if failure else 0
        return RawRow(item_id=job.item.item_id, first=first, second=second, failed=failure is not None, tries=tries,
                      exam=data.exam, model=data.model, prompt=_text_hash(REASON_SYSTEM_PROMPT, job.user),
                      code=code), failure

    todo = sorted((job for job in jobs if not is_done(job)), key=failed_before)   # 실패했던 문항은 맨 뒤로
    progress = _Progress("이유 만들기", len(jobs), len(jobs) - len(todo))
    failures = _Failures()
    made = second_added = 0
    with closing(_in_parallel(make, todo, workers)) as results:   # 파일은 이 스레드만 쓴다
        for _, (row, failure) in results:
            saved = done.get(row.item_id)
            done[row.item_id] = row
            if saved:   # 이미 있는 줄은 덧붙일 수 없어 파일을 통째로 바꿔 쓴다
                _write(path, _jsonl(list(done.values())))
            else:
                _append(path, row)
            if failure:
                failures.add(failure)
                continue
            failures.success()
            if saved and not saved.failed:
                second_added += 1
            else:
                made += 1
            progress.step()
    rows = [done[job.item.item_id] for job in jobs if job.item.item_id in done]
    return {"set": name, "n": len(jobs), "made": made, "second_added": second_added, "failed": failures.count,
            "second_calls": sum(row.second is not None for row in rows),
            "format_errors": sum(call.format_error for row in rows for call in (row.first, row.second) if call),
            "model": data.model, "exam": data.exam, "code": code, "workers": workers}


# ---- 심판 ----

def judge_user_prompt(question: str, risk_type: str, conditions: Conditions, reasons: list[Reason]) -> str:
    def said(value) -> str:
        return "언급 없음" if value is None else str(value)

    lines = [f"고객 위험 성향: {risk_type}", f"고객 질문: {question}",
             f"투자 목적: {said(conditions.purpose)}", f"투자 기간(개월): {said(conditions.period_months)}",
             f"투자 금액(원): {said(conditions.amount_won)}", "", f"쌍 {len(reasons)}개:"]
    for number, reason in enumerate(reasons, 1):
        lines += [f"{number}. 이유: {reason.text}", f"   인용: {reason.quote}"]
    return "\n".join(lines)


def judge(question: str, risk_type: str, conditions: Conditions, reasons: list[Reason],
          llm: LLM) -> list[bool] | None:
    """이유마다 인용이 뒷받침하는지. 답의 개수나 형식이 틀리면 None이고, 그 이유는 모두 거짓으로 본다."""
    size = len(reasons)
    schema = create_model("JudgeOutput", verdicts=(list[bool], Field(min_length=size, max_length=size)))
    try:
        return llm.chat_json(JUDGE_SYSTEM_PROMPT, judge_user_prompt(question, risk_type, conditions, reasons),
                             schema).verdicts
    except LLMOutputError:
        return None


def load_judge_cases() -> list[JudgeCase]:
    records = json.loads((REPO / "fixtures" / "judge_pairs.json").read_text(encoding="utf-8"))
    return [JudgeCase.model_validate(record) for record in records]


def judge_check(make_llm: Callable[..., LLM], sleep: Callable[[float], None]) -> dict:
    """지어낸 20쌍으로 심판을 시험한다. 실제로 쓸 때처럼 질문 하나의 쌍을 한 번에 묻는다."""
    llm = _PatientLLM(make_llm(temperature=0.0), sleep)
    results: list[tuple[JudgePair, bool]] = []
    format_errors = 0
    for case in load_judge_cases():
        reasons = [Reason(text=pair.text, quote=pair.quote) for pair in case.pairs]
        verdicts = judge(case.question, case.risk_type, case.conditions, reasons, llm)
        format_errors += verdicts is None
        results += zip(case.pairs, verdicts or [False] * len(reasons))
    right = sum(pair.supported == verdict for pair, verdict in results)
    bad = [(pair.kind, not verdict) for pair, verdict in results if not pair.supported]
    caught = sum(hit for _, hit in bad)
    return {"n": len(results), "right": right, "bad": len(bad), "bad_caught": caught,
            "caught_by_kind": {kind: {"n": sum(k == kind for k, _ in bad),
                                      "caught": sum(hit for k, hit in bad if k == kind)}
                               for kind in sorted({k for k, _ in bad})},
            "format_errors": format_errors,
            "adopt": right >= JUDGE_MIN_RIGHT and caught >= JUDGE_MIN_CAUGHT, "model": llm.model}


def _in_order(job: Job, accepted: dict[str, list[Reason]]) -> list[Reason]:
    return [reason for pid in job.golds for reason in accepted[pid]]


class _Judge:
    """문항마다 한 번 묻고 파일에 남긴다. 물어볼 글이 같으면 저장된 답을 쓴다."""

    def __init__(self, path: Path, llm: LLM):
        self.path, self.llm = path, llm
        self.saved = {row.key: row for row in read_jsonl(path, JudgeRow)}
        self.failures = _Failures()
        self.format_errors = 0

    def _key(self, job: Job, reasons: list[Reason]) -> str:
        return _text_hash(self.llm.model, JUDGE_SYSTEM_PROMPT, job.item.item_id,
                          judge_user_prompt(job.item.question, job.item.risk_type, job.conditions, reasons))

    def ask(self, asked: list[tuple[Job, dict[str, list[Reason]]]], workers: int, progress: _Progress) -> None:
        """저장된 답이 없는 문항만 묻는다. 서버 오류로 답을 못 받은 문항은 저장하지 않는다."""
        todo = []
        for job, accepted in asked:
            reasons = _in_order(job, accepted)
            key = self._key(job, reasons)
            if not reasons or key in self.saved:
                progress.step()
            else:
                todo.append((job, reasons, key))

        def work(one: tuple[Job, list[Reason], str]) -> list[bool] | None | Exception:
            job, reasons, _ = one
            try:
                return judge(job.item.question, job.item.risk_type, job.conditions, reasons, self.llm)
            except SERVER_ERRORS as error:
                return error

        with closing(_in_parallel(work, todo, workers)) as results:   # 파일은 이 스레드만 쓴다
            for (job, _, key), verdicts in results:
                if isinstance(verdicts, Exception):
                    self.failures.add(verdicts)   # 잇달아 실패하면 여기서 멈춘다
                else:
                    row = JudgeRow(item_id=job.item.item_id, key=key, verdicts=verdicts)
                    _append(self.path, row)
                    self.saved[key] = row
                    self.failures.success()
                progress.step()

    def keep(self, job: Job, batches: list[dict[str, list[Reason]]],
             rejected: Counter) -> tuple[dict[str, list[Reason]], str | None]:
        """ask 뒤에 부른다. 심판이 참이라고 한 이유와, 문항을 빼야 하면 그 까닭. 버린 이유는 rejected에 센다."""
        kept: dict[str, list[Reason]] = {pid: [] for pid in job.golds}
        broken = False
        for batch in batches:
            reasons = _in_order(job, batch)
            if not reasons:
                continue
            row = self.saved.get(self._key(job, reasons))
            if row is None:
                return kept, "만들지 못함"
            if row.verdicts is None:
                broken = True
                self.format_errors += 1
                rejected["심판 형식 오류"] += len(reasons)
                continue
            rejected["심판"] += row.verdicts.count(False)
            left = iter(row.verdicts)
            for pid in job.golds:
                kept[pid] += [reason for reason in batch[pid] if next(left)]
        if all(kept.values()):
            return kept, None
        return kept, "심판 형식 오류" if broken else "심판"


# ---- 모자란 이유 채우기 ----

def _topup_user(job: Job, short: list[str], kept: dict[str, list[Reason]], by_id: dict[str, Product]) -> str:
    user = exam_user_prompt(job.item.model_copy(update={"candidate_ids": short}), job.conditions, by_id)
    used = [f"- {pid}: {reason.text}" for pid in short for reason in kept[pid]]
    return user + ("\n\n이미 쓴 이유:\n" + "\n".join(used) if used else "")


def top_up(name: str, rounds: int, workers: int, make_llm: Callable[..., LLM],
           sleep: Callable[[float], None]) -> dict:
    """규칙과 심판을 거친 이유가 WANTED_REASONS개가 안 되는 상품만 보여 주고 더 쓰게 한다. 문항마다 rounds번까지."""
    judge_llm = _PatientLLM(make_llm(temperature=0.0), sleep)
    writer = _PatientLLM(make_llm(temperature=TOPUP_TEMPERATURE), sleep)
    folder = _sft_dir()
    path = folder / f"{name}.extra.jsonl"
    data = _load_data(name, judge_llm.model, _load_products())
    raw = _load_raw(folder / f"{name}.raw.jsonl", data)
    if not raw:
        raise ScoreError(f"{name}.raw.jsonl이 없습니다. 먼저 python -m finetune.build generate --set {name}을 돌리세요")
    extra = _load_extra(path, data)
    judge_ = _Judge(folder / f"{name}.judge.jsonl", judge_llm)
    jobs = [data.job(item) for item in data.items if item.item_id in raw and not raw[item.item_id].failed]
    code = _code_fingerprint()
    failures = _Failures()
    not_judged = 0

    def short_products() -> list[tuple[Job, list[str], dict[str, list[Reason]]]]:
        nonlocal not_judged
        accepted = [(job, _accept_batches(job, raw[job.item.item_id], extra.get(job.item.item_id, []), data.by_id)[0])
                    for job in jobs]
        asked = [(job, batch) for job, batches in accepted for batch in batches]
        judge_.ask(asked, workers, _Progress("심판", len(asked), 0))
        found, not_judged = [], 0
        for job, batches in accepted:
            kept, why = judge_.keep(job, batches, Counter())
            if why == "만들지 못함":   # 심판이 못 본 이유가 있다. 모자란지는 다음에 심판이 답한 뒤에 안다
                not_judged += 1
                continue
            short = [pid for pid in job.golds if len(_distinct(kept[pid])) < WANTED_REASONS]
            if short:
                found.append((job, short, kept))
        return found

    def work(one: tuple[Job, list[str], dict[str, list[Reason]]]) -> Call | Exception:
        job, short, kept = one
        try:
            return _ask(writer, TOPUP_SYSTEM_PROMPT, _topup_user(job, short, kept, data.by_id))
        except SERVER_ERRORS as error:
            return error

    short = short_products()
    before = sum(len(pids) for _, pids, _ in short)
    asked = format_errors = 0
    for turn in range(1, rounds + 1):
        todo = [one for one in short if len(extra.get(one[0].item.item_id, [])) < turn]
        if not todo:
            continue
        progress = _Progress(f"채우기 {turn}/{rounds}", len(todo), 0)
        with closing(_in_parallel(work, todo, workers)) as results:   # 파일은 이 스레드만 쓴다
            for (job, _, _), call in results:
                if isinstance(call, Exception):
                    failures.add(call)
                else:
                    _append(path, ExtraRow(item_id=job.item.item_id, call=call, exam=data.exam,
                                           model=data.model, code=code))
                    extra[job.item.item_id].append(call)
                    failures.success()
                    asked += 1
                    format_errors += call.format_error
                progress.step()
        short = short_products()
    return {"set": name, "n": len(jobs), "asked": asked, "format_errors": format_errors,
            "failed": failures.count + judge_.failures.count, "not_judged": not_judged,
            "short_before": before, "short_after": sum(len(pids) for _, pids, _ in short),
            "model": data.model, "exam": data.exam, "code": code, "workers": workers}


# ---- 거르기 ----

def _drop_reason(calls: list[Call], accepted: dict[str, list[Reason]]) -> str | None:
    """이유가 하나도 없는 정답이 있으면 그 문항을 빼는 까닭."""
    if all(accepted.values()):
        return None
    if all(call.format_error for call in calls):
        return "형식 오류"
    written = {r.product_id for call in calls for r in call.recommendations}
    return "통과한 이유 없음" if written.issuperset(accepted) else "빠진 상품"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _review_text(picked: list[tuple[Job, list[Recommendation]]], by_id: dict[str, Product]) -> str:
    lines = ["> 작성자만 읽는 파일입니다. 실제 자료가 들어 있으니 다른 곳에 옮기거나 붙여 넣지 마세요.",
             "> 이유마다 볼 것: 이 고객의 질문에 맞는 말인지, 인용이 그 이유를 정말 뒷받침하는지, 지어낸 특징은 없는지.",
             "> 문장도 보세요: 뜻이 통하지 않거나, 설명을 베꼈거나, 수익을 장담하는 말이 있으면 문항 번호를 적어 두세요."]
    for number, (job, recommendations) in enumerate(picked, 1):
        lines += ["", f"## {number}번 문항", "", f"- 고객 질문: {_one_line(job.item.question)}",
                  f"- 투자성향: {job.item.risk_type}"]
        for recommendation in recommendations:
            product = by_id[recommendation.product_id]
            lines += ["", f"### {_one_line(product.product_name)} (위험등급 {product.risk_grade})", ""]
            for order, reason in enumerate(recommendation.reasons, 1):
                lines += [f"{order}. 이유: {reason.text}", f"   - 인용: {_one_line(reason.quote)}"]
    return "\n".join(lines) + "\n"


def _minimum(name: str) -> int:
    return MIN_TRAIN if name == "train" else MIN_TUNE


def finalize(name: str, use_judge: bool, min_reasons: int, workers: int, make_llm: Callable[..., LLM],
             sleep: Callable[[float], None]) -> dict:
    folder = _sft_dir()
    sft_path, report_path = folder / f"{name}.sft.jsonl", folder / f"{name}.report.json"
    for path in (report_path, sft_path):   # 중간에 멈추면 예전 결과가 새 결과처럼 보이지 않게 먼저 지운다
        path.unlink(missing_ok=True)
    llm = _PatientLLM(make_llm(temperature=0.0), sleep)
    data = _load_data(name, llm.model, _load_products())
    raw = _load_raw(folder / f"{name}.raw.jsonl", data)
    if not raw:
        raise ScoreError(f"{name}.raw.jsonl이 없습니다. 먼저 python -m finetune.build generate --set {name}을 돌리세요")
    extra = _load_extra(folder / f"{name}.extra.jsonl", data)
    judge_ = _Judge(folder / f"{name}.judge.jsonl", llm) if use_judge else None
    dropped: Counter = Counter()
    rejected: Counter = Counter()
    checked: list[tuple[Job, list[dict[str, list[Reason]]]]] = []   # 규칙을 통과한 문항. 문제 파일의 순서
    progress = _Progress("거르기", len(raw), 0)
    for item in data.items:
        row = raw.get(item.item_id)
        if row is None:
            continue
        if row.failed:
            dropped["만들지 못함"] += 1
            progress.step()
            continue
        job = data.job(item)
        more = extra.get(item.item_id, [])
        batches, problems = _accept_batches(job, row, more, data.by_id)
        rejected += problems
        why = _drop_reason([call for call in (row.first, row.second, *more) if call], _merge(job, batches))
        if why is not None:
            dropped[why] += 1
        else:
            checked.append((job, batches))
            if judge_:
                progress.total += len(batches) - 1   # 심판은 묶음마다 센다
        if why is not None or judge_ is None:
            progress.step()
    if judge_:
        judge_.ask([(job, batch) for job, batches in checked for batch in batches], workers, progress)

    kept: list[tuple[Job, list[Recommendation]]] = []
    examples: list[SftExample] = []
    for job, batches in checked:
        accepted, why = judge_.keep(job, batches, rejected) if judge_ else (_merge(job, batches), None)
        accepted = {pid: _distinct(reasons)[:MAX_REASONS] for pid, reasons in accepted.items()}
        if why is None and min(map(len, accepted.values())) < min_reasons:
            why = "이유 부족"
        if why is not None:
            dropped[why] += 1
            continue
        recommendations = [Recommendation(product_id=pid, reasons=accepted[pid]) for pid in job.golds]
        kept.append((job, recommendations))
        examples.append(SftExample(
            item_id=job.item.item_id, answer=format_answer(recommendations),
            prompt=render_prompt(RECOMMEND_SYSTEM_PROMPT, exam_user_prompt(job.item, job.conditions, data.by_id))))

    content = _jsonl(examples)
    not_generated = len(data.items) - len(raw)
    reason_counts = [len(r.reasons) for _, recommendations in kept for r in recommendations]
    lengths = [len(example.answer) for example in examples]
    report = {
        "set": name, "n": len(data.items), "not_generated": not_generated, "kept": len(examples),
        "lines": len(examples), "sha256": _sha256(content.encode("utf-8")),
        "dropped": dict(dropped), "rejected_reasons": dict(+rejected),
        "mean_reasons_per_product": round(sum(reason_counts) / len(reason_counts), 2) if reason_counts else 0.0,
        "gold_counts": {str(n): count for n, count in sorted(Counter(len(r) for _, r in kept).items())},
        "by_risk_type": dict(sorted(Counter(job.item.risk_type for job, _ in kept).items())),
        "answer_chars": {"median": median(lengths) if lengths else 0, "max": max(lengths, default=0)},
        "min_reasons": min_reasons, "judge": use_judge, "judge_format_errors": judge_.format_errors if judge_ else 0,
        "model": data.model, "exam": data.exam, "code": _code_fingerprint(),
        "stop": not_generated > 0 or dropped["만들지 못함"] > MAX_NOT_MADE or len(examples) < _minimum(name),
    }
    _write(sft_path, content)
    shown = {**report, "workers": workers}   # 자료와 보고서는 동시에 몇 개를 돌렸든 같다
    if name == "train":
        picked = random.Random(0).sample(kept, min(REVIEW_COUNT, len(kept)))
        review = folder / "review10.md"
        _write(review, _review_text(picked, data.by_id))
        shown["review"] = str(review)
    _write(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")   # 다 끝났다는 표시라 맨 마지막이다
    return shown


# ---- 최종 점검 ----

def ollama_render(llm: OllamaLLM, system: str, user: str) -> str:
    """Ollama가 모델에 실제로 보낼 글. 답은 만들지 않는다."""
    response = llm.client._request_raw("POST", "/api/chat", json={   # chat()에는 이 옵션이 없다
        "model": llm.model, "stream": False, "think": False, "_debug_render_only": True,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": llm.temperature, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}})
    rendered = (response.json().get("_debug_info") or {}).get("rendered_template")
    if rendered is None:
        raise ScoreError("Ollama가 _debug_render_only에 답하지 않습니다. Ollama 버전을 확인하세요")
    return rendered


def _answer_problems(answer: str, job: Job, by_id: dict[str, Product], min_reasons: int) -> set[str]:
    try:
        recommendations = RecommenderOutput.model_validate_json(answer).recommendations
    except ValidationError:
        return {"답 형식"}
    problems = set()
    if answer != format_answer(recommendations):
        problems.add("답 모양")
    if [r.product_id for r in recommendations] != job.golds:
        return problems | {"정답 상품과 다름"}
    seen: set[str] = set()
    for recommendation in recommendations:
        product = by_id[recommendation.product_id]
        if not min_reasons <= len(recommendation.reasons) <= MAX_REASONS:
            problems.add("이유 개수")
        if len(_distinct(recommendation.reasons)) < len(recommendation.reasons):
            problems.add("같은 인용")
        for reason in recommendation.reasons:
            if reason_problem(reason, product, job.numbers, job.shown, seen) is not None:
                problems.add("이유 규칙")
            if reason.quote not in product.description[:DESCRIPTION_LIMIT]:
                problems.add("원문과 다른 인용")
            seen.add(reason_key(reason.text))
    return problems


def _prompt_problems(prompt: str, job: Job, by_id: dict[str, Product],
                     render: Callable[[str, str], str]) -> set[str]:
    """저장된 프롬프트를 믿지 않고 문제 파일에서 다시 만든 글과 견준다."""
    item = job.item
    user = exam_user_prompt(item, job.conditions, by_id)
    problems = set()
    if prompt != render_prompt(RECOMMEND_SYSTEM_PROMPT, user):
        problems.add("프롬프트")
    if prompt != render(RECOMMEND_SYSTEM_PROMPT, user):
        problems.add("Ollama 글과 다름")
    if any(pid in prompt for pid in item.candidate_ids
           if pid in item.unsuitable_ids or not is_suitable(item.risk_type, by_id[pid])):
        problems.add("부적합 상품")
    return problems


def _read_examples(content: bytes) -> tuple[list[SftExample], int]:
    """점검은 파일을 고치지 않는다. 읽을 수 없는 줄은 세기만 한다."""
    examples, broken = [], 0
    for line in content.split(b"\n"):
        if not line.strip():
            continue
        try:
            examples.append(SftExample.model_validate_json(line))
        except ValidationError:
            broken += 1
    return examples, broken


def _report_problems(name: str, report: dict, content: bytes, lines: int) -> set[str]:
    """finalize가 끝까지 돌아 쓴 바로 그 파일인지. 줄 끝에서 잘린 파일은 줄마다 보아서는 알 수 없다."""
    problems = set()
    if report.get("stop") is not False or lines < _minimum(name):
        problems.add("완성되지 않음")
    if report and (report.get("sha256") != _sha256(content) or report.get("lines") != lines
                   or report.get("kept") != lines):
        problems.add("보고서와 다름")
    return problems


def question_hash(question: str) -> str:
    return _sha256(normalize_name(question).encode("utf-8"))


def _validation_hashes() -> set[str]:
    """검증 폴더 질문의 해시. 검증 폴더가 없는 서버에서는 데스크톱에서 만든 해시 파일을 읽는다."""
    path = exam_dir() / "validation.sha256"
    if path.exists():
        return set(path.read_text(encoding="ascii").split())
    return {question_hash(label.question) for label in load_labels(aihub_data_dir(), "Validation")}


def audit(make_llm: Callable[..., LLM], render: Callable[[LLM, str, str], str]) -> dict:
    """완성된 두 파일을 문제 파일부터 다시 검사한다. 모두 통과했을 때만 학습이 확인할 manifest.json을 쓴다."""
    folder = _sft_dir()
    manifest = folder / "manifest.json"
    manifest.unlink(missing_ok=True)
    llm = make_llm(temperature=0.0)
    contents: dict[str, bytes] = {}
    reports: dict[str, dict] = {}
    for name in SETS:
        path = folder / f"{name}.sft.jsonl"
        if not path.exists():
            raise ScoreError(f"{path.name}이 없습니다. 먼저 python -m finetune.build finalize --set {name}을 돌리세요")
        contents[name] = path.read_bytes()
        report_path = folder / f"{name}.report.json"
        reports[name] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    judged = reports["train"].get("judge")
    min_reasons = reports["train"].get("min_reasons", 1)
    by_id = _load_products()
    dev = _load_exam(exam_dir() / "dev.jsonl")
    dev_ids = {item.item_id for item in dev}
    dev_questions = {normalize_name(item.question) for item in dev}
    validation = _validation_hashes()
    if not dev or not validation:
        raise ScoreError("개발용 문제나 검증 폴더의 질문이 비어 있어 겹치는지 볼 수 없습니다")

    failures: dict[str, Counter] = {name: Counter() for name in SETS}
    counts: dict[str, int] = {}
    parsed = {name: _read_examples(content) for name, content in contents.items()}
    progress = _Progress("점검", sum(len(examples) for examples, _ in parsed.values()), 0)
    train_ids: set[str] = set()
    train_questions: set[str] = set()
    for name in SETS:
        data = _load_data(name, llm.model, by_id)
        items = {item.item_id: item for item in data.items}
        examples, broken = parsed[name]
        counts[name] = len(examples)
        found = failures[name]
        found["읽을 수 없는 줄"] += broken
        found.update(_report_problems(name, reports[name], contents[name], len(examples) + broken))
        if all(reports.values()) and reports["tune"].get("judge") != judged:
            found["심판 여부가 서로 다름"] += 1
        if all(reports.values()) and reports["tune"].get("min_reasons", 1) != min_reasons:
            found["최소 이유 수가 서로 다름"] += 1
        ids: set[str] = set()
        questions: set[str] = set()
        for example in examples:
            progress.step()
            item = items.get(example.item_id)
            question = normalize_name(item.question) if item else None
            problems = set()
            if example.item_id in ids or question in questions:
                problems.add("겹친 문항")
            if example.item_id in dev_ids or question in dev_questions:
                problems.add("개발용과 겹침")
            if item and question_hash(item.question) in validation:
                problems.add("검증 폴더와 겹침")
            if example.item_id in train_ids or question in train_questions:   # train을 볼 때는 비어 있다
                problems.add("학습용과 겹침")
            ids.add(example.item_id)
            if item is None:
                problems.add("문제 파일에 없는 문항")
            else:
                questions.add(question)
                job = data.job(item)
                problems |= _answer_problems(example.answer, job, by_id, min_reasons)
                problems |= _prompt_problems(example.prompt, job, by_id, lambda s, u: render(llm, s, u))
            found.update(problems)
        if name == "train":
            train_ids, train_questions = ids, questions

    shown = {name: dict(+found) for name, found in failures.items() if +found}
    if not shown:
        files = {f"{name}.sft.jsonl": {"sha256": _sha256(contents[name]), "n": counts[name]} for name in SETS}
        _write(manifest, json.dumps({"judge": judged, "files": files}, ensure_ascii=False, indent=2) + "\n")
    return {"ok": not shown, "n": counts, "judge": judged, "min_reasons": min_reasons, "failures": shown}


# ---- 명령 ----

def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상이어야 합니다")
    return number


def main(argv: list[str] | None = None, make_llm: Callable[..., LLM] = timed_ollama,
         render: Callable[[LLM, str, str], str] = ollama_render,
         sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(prog="python -m finetune.build")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("judge-check", help="지어낸 20쌍으로 심판을 시험한다")
    making = commands.add_parser("generate", help="정답 상품의 이유를 만든다. 끊기면 같은 명령으로 이어 돈다")
    making.add_argument("--limit", type=_positive, default=None, help="앞에서부터 N문항만")
    filling = commands.add_parser("top-up", help=f"이유가 {WANTED_REASONS}개가 안 되는 상품만 더 쓰게 한다")
    filling.add_argument("--rounds", type=_positive, default=TOPUP_ROUNDS, help="문항마다 더 부르는 횟수의 한도")
    filtering = commands.add_parser("finalize", help="규칙으로 걸러 학습 자료를 쓴다")
    filtering.add_argument("--judge", action="store_true", help="인용이 이유를 뒷받침하는지 모델에게 한 번 더 묻는다")
    filtering.add_argument("--min-reasons", type=int, choices=range(1, MAX_REASONS + 1), default=1, metavar="N",
                           help="상품마다 이유가 N개가 안 되는 문항은 뺀다")
    for command in (making, filling, filtering):
        command.add_argument("--set", dest="set_name", choices=SETS, required=True)
        command.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=1, metavar="N",
                             help=f"동시에 돌릴 문항 수(1~{MAX_WORKERS})")
    commands.add_parser("audit", help="완성된 자료를 처음부터 다시 검사한다")
    args = parser.parse_args(argv)

    try:
        if args.command == "judge-check":
            result = judge_check(make_llm, sleep)
        elif args.command == "audit":
            result = audit(make_llm, render)
        else:
            with _lock(_sft_dir()):
                if args.command == "generate":
                    result = generate(args.set_name, args.limit, args.workers, make_llm, sleep)
                elif args.command == "top-up":
                    result = top_up(args.set_name, args.rounds, args.workers, make_llm, sleep)
                else:
                    result = finalize(args.set_name, args.judge, args.min_reasons, args.workers, make_llm, sleep)
    except (ScoreError, RuntimeError, FileNotFoundError, *SERVER_ERRORS) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    failed = result.get("stop") or result.get("failed") or result.get("ok") is False or result.get("adopt") is False
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
