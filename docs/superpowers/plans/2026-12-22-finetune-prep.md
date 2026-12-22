# 파인튜닝 준비 구현 계획서

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 서버에 접속하면 명령 몇 개로 학습을 시작할 수 있게, 엄격하게 검사한 학습 자료와 끝까지 연습해 본 학습·변환 프로그램을 만든다.

**Architecture:** `finetune/` 꾸러미를 새로 만든다. 자료 만들기(순수 함수 + Ollama 호출)는 데스크톱의 지금 환경에서 돈다. 학습과 합치기는 별도 리눅스 환경(서버, 데스크톱 WSL)에서만 돌고, 무거운 라이브러리는 함수 안에서 불러 테스트가 지금 환경에서 돈다.

**Tech Stack:** 자료: 지금 환경 그대로. 학습: Python 3.12, unsloth, transformers v5, trl, peft. 변환: llama.cpp b13494, Ollama 0.40.25.

**Spec:** `docs/specs/2026-12-22-finetune-run-plan.md`

**브랜치:** `feat/condition-search` 끝에서 `feat/finetune-prep`.

**작업별 모델:** 모두 구현 Opus, 리뷰 Opus. 실패하면 서버 시간을 잃으므로 아끼지 않는다.

## Global Constraints

- 채점 코드 지문에 든 파일(`agents/llm.py`, `agents/recommender.py`, `agents/extractor.py`, `core/models.py`, `rules/fact_check.py`, `rules/suitability.py`, `eval/exam.py`, `eval/score.py`)은 **한 글자도 고치지 않는다.**
- 개발용 문제(`dev.jsonl`)와 검증 폴더의 내용은 학습 자료에 들어가지 않는다. 겹침 검사에만 쓴다.
- 자료와 결과 파일은 저장소 밖 `EXAM_DIR/sft`에만 쓴다. 화면 출력은 집계뿐이다. 예외는 작성자만 읽는 `review10.md` 파일이며, 화면에는 그 경로만 찍는다.
- 테스트는 실제 Ollama, GPU, 인터넷을 쓰지 않는다. unsloth, torch가 없는 환경에서도 전체 테스트가 돈다.
- 사람이 보는 문구와 주석은 한국어다. 경고 0. 커밋 작성자는 noreply.

## Review Focus

- **학습할 때의 글과 채점할 때의 글이 한 글자라도 다르다:** 멈추고 몇 개가 다른지 알려야 한다. (Task 1, 2)
- **밤새 돌다가 끊긴다:** 같은 명령으로 이어져야 하고 끝난 문항을 다시 만들지 않아야 한다. (Task 2)
- **모델이 정답 상품 일부를 빠뜨리거나 없는 상품을 쓴다:** 그 문항이 조용히 반쪽짜리 정답으로 들어가면 안 된다. (Task 2)
- **학습이 저장 도중 꺼진다:** 반쯤 쓴 저장본에서 이어 돌지 않고, 온전한 마지막 저장본을 골라야 한다. (Task 3)
- **붙인 학습 결과가 아무 효과도 없다:** 합치기가 조용히 성공하지 않고 멈춰야 한다. (Task 4)

---

### Task 1: 학습 글 모양과 엄격한 이유 검사

**Files:** Create `finetune/__init__.py`, `finetune/sft.py`, `tests/finetune/test_sft.py`; Modify `pyproject.toml` (packages에 `finetune`)

**Interfaces — Produces:**
- `render_prompt(system: str, user: str) -> str`: `"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"`. 앞뒤 공백을 다듬지 않는다(Ollama가 보내는 그대로다)
- `ANSWER_END = "<|im_end|>"`
- `exam_user_prompt(item: ExamItem, conditions: Conditions, by_id: dict[str, Product]) -> str`: 채점기가 보내는 user 글과 같다
- `format_answer(recommendations: list[Recommendation]) -> str`: 지금 모델이 쓰는 JSON 모양 그대로다. 아래 글자 그대로:

```
{
  "recommendations": [
    {
      "product_id": "F-003",
      "reasons": [
        {"text": "…", "quote": "…"},
        {"text": "…", "quote": "…"}
      ]
    },
    {
      …
    }
  ]
}
```
- `reason_problem(reason: Reason, product: Product, allowed_numbers: set[str], product_ids: Iterable[str], seen: set[str]) -> str | None`: 처음 걸린 사유의 한국어 이름
- `SftExample(BaseModel)`: `item_id, prompt, answer`

**엄격한 이유 규칙** (이 순서로 본다)
1. `사실 검증`: `rules.fact_check.fact_check`가 그 이유를 지운다
2. `안 보이는 인용`: 원문 구절이 설명 앞 `DESCRIPTION_LIMIT`자 안에 통째로 있지 않다
3. `길이`: `text`가 15자 미만이거나 200자를 넘는다
4. `베낌`: 공백과 문장부호를 뺀 `text`가 인용과 같거나 한쪽이 다른 쪽을 품는다
5. `금지 낱말`: `text`에 상품 ID나 `후보`, `정답`, `JSON`, `quote`, `product_id`, `상품 설명`이 있다
6. `문장 모양`: 줄바꿈이 있거나 `다.`, `요.`로 끝나지 않는다
7. `중복`: 공백을 뺀 `text`가 `seen`에 있다

- [ ] 실패하는 테스트: `render_prompt`의 글자 그대로 비교. `score_item`을 `FakeLLM`으로 돌려 잡은 system·user가 `RECOMMEND_SYSTEM_PROMPT`·`exam_user_prompt`와 같다(적극투자형과 공격투자형 각 하나). `format_answer`가 위 모양과 같고 `RecommenderOutput.model_validate_json`으로 돌아오며, 글 안의 따옴표와 줄바꿈이 깨지지 않는다. 규칙 7개마다 걸리는 예와 안 걸리는 예.
- [ ] 구현 → 전체 테스트 → 커밋 `feat: 학습 글을 채점할 때와 똑같이 만들고 이유를 엄격하게 거른다`

### Task 2: 이유 만들기와 최종 점검

**Files:** Create `finetune/build.py`, `fixtures/judge_pairs.json`, `tests/finetune/test_build.py`

**Interfaces — Consumes:** Task 1, `load_items`, `extract_all`의 조건 파일(`<묶음>.conditions.jsonl`), `read_jsonl`(`eval/score.py`), `OllamaLLM(temperature=...)`
**Produces:** 명령 네 개. 모두 `python -m finetune.build <명령>`이고 집계 JSON 한 줄만 찍는다.
- `judge-check`: 심판을 지어낸 20쌍(`fixtures/judge_pairs.json`: 맞는 근거 10, 엉뚱한 근거 10)으로 시험한다. 맞힌 수와 엉뚱한 것을 잡은 수를 찍는다
- `generate --set train|tune [--limit N]`: 문항마다 `sft/<묶음>.raw.jsonl`에 한 줄씩 덧붙인다. 이어 돌 수 있다
- `finalize --set train|tune [--judge]`: 거르고 `sft/<묶음>.sft.jsonl`과 `sft/<묶음>.report.json`을 쓴다. `train`이면 무작위 10개(시드 0)를 `sft/review10.md`에 사람이 읽기 좋게 쓴다
- `audit`: 완성된 두 파일을 처음부터 다시 검사한다. 하나라도 걸리면 종료 코드 1

**이유 만들기 규칙**
- 모델에게는 권할 수 있는 정답 상품만 `candidate_ids` 순서로 보여 준다. user 글은 `build_recommend_prompt`에 정답 상품만 넣어 만든다. system 글은 아래 그대로다.

```
당신은 금융 상담 보조 도구입니다. 아래 상품은 모두 이 고객에게 권하기로 이미 정해졌습니다. 상품마다 권하는 이유를 쓰세요.
- 모든 상품을 하나도 빠뜨리지 말고, 주어진 순서대로 쓰세요.
- 상품마다 reasons에 이유를 2~3개 쓰세요.
- text는 고객의 상황(목적, 기간, 금액, 투자성향)과 상품의 특징을 이어서 자기 말로 쓴 한 문장입니다. 상품 설명을 그대로 옮기지 마세요.
- quote에는 그 이유를 뒷받침하는 구절을 상품 설명에서 글자 그대로 베껴 쓰세요.
- 원금 보장, 확정 수익 같은 단정 표현을 쓰지 마세요.
- 숫자는 상품 설명에 적힌 그대로 쓰세요.
JSON으로만 답하세요.
```
- 온도 0으로 한 번 만든다. 빠진 상품이 있거나 규칙을 통과한 이유가 하나도 없는 상품이 있으면 온도 0.3으로 한 번 더 만들고, 두 번의 통과한 이유를 합친다. 정답이 아닌 상품은 버린다.
- `raw.jsonl` 한 줄: `item_id`, 두 번의 원본 출력, 형식 오류 여부, 문제 파일 해시, 코드 지문(`finetune/sft.py`, `finetune/build.py`). 규칙이 바뀌어도 모델을 다시 부르지 않고 `finalize`만 다시 돌리게 원본을 그대로 둔다. 해시나 지문 가운데 **만들기에 영향을 주는 것**(문제 파일, 위 system 글, 모델 이름)이 다르면 이어 돌지 않는다.
- 심판(`--judge`)은 문항마다 한 번, 남은 (text, quote) 쌍을 번호를 붙여 보여 주고 참·거짓 목록을 받는다. 개수가 다르면 그 문항의 이유를 모두 거짓으로 본다. 결과는 `sft/<묶음>.judge.jsonl`에 덧붙여 다시 쓴다. `text`의 주장을 `quote`가 뒷받침하면 참이다. 고객의 상황을 말한 부분은 질문에 있으면 인정한다.
- 상품마다 통과한 이유 앞에서 최대 3개. 인용은 `find_quote`의 원문 구절로 바꾼다. 하나라도 이유가 없는 정답이 있으면 문항을 뺀다.

**`report.json`:** 문항 수, 남은 수, 뺀 이유별 수, 이유 사유별 버린 수, 상품당 평균 이유 수, 정답 개수 분포, 투자성향별 남은 수, 답 길이(중앙값, 최대). `train`이 1,200개보다 적으면 `"stop": true`이고 종료 코드 1.

**`audit`이 다시 보는 것:** 답이 `RecommenderOutput`으로 읽힌다. 상품이 정답과 순서까지 같다. 모든 이유가 Task 1 규칙을 통과한다. `item_id`가 겹치지 않고 `dev`에 없으며, 공백을 지운 질문이 `dev`와 검증 폴더 질문에 없다. `train`과 `tune`이 겹치지 않는다. `prompt`가 Ollama의 `_debug_render_only` 결과와 글자까지 같다(전부. GPU를 쓰지 않는다). 프롬프트에 부적합 상품이 없다.

- [ ] 실패하는 테스트(가짜 LLM과 가짜 렌더러): 빠진 상품이 있으면 두 번째 호출이 온도 0.3이다. 두 번 합쳐도 없으면 문항이 빠지고 사유가 세어진다. 정답이 아닌 상품은 답에 없다. 답의 상품 순서가 후보 순서다. 이어 돌기에서 끝난 문항은 다시 부르지 않는다. 글자 중간에서 끊긴 마지막 줄을 견딘다. 심판 개수 불일치는 모두 거짓. `audit`이 걸러야 할 것(정답 하나 빠짐, dev 질문 섞임, 렌더 한 글자 차이, 베낀 이유)마다 1을 돌려준다. 출력에 질문, 상품 이름, 문항 ID가 없다.
- [ ] 구현 → 전체 테스트 → 커밋 `feat: 정답 상품의 이유를 만들고 엄격하게 거른 학습 자료를 쓴다`

### Task 3: 학습 프로그램과 사전 시험

**Files:** Create `finetune/train.py`, `finetune/server/setup.sh`, `finetune/server/run.sh`, `finetune/requirements-train.txt`, `tests/finetune/test_train.py`

**Produces:** `python finetune/train.py preflight|train --data DIR --model NAME --out DIR [--hours H]`. 저장소의 다른 꾸러미를 불러오지 않는 파일 하나라 서버에는 이 파일과 자료만 옮긴다.

**정한 값** (설계 3장): bf16 LoRA r 16, alpha 16, dropout 0. 대상 `q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj`. 학습률 1e-4, linear, warmup 10, weight decay 0.01, `adamw_8bit`, 배치 1, 누적 8, 시드 3407, 최대 16,384토큰, 최대 2바퀴, 4분의 1바퀴마다 저장.

**순수 함수로 떼어 테스트할 것:**
- `encode(tokenizer, prompt, answer) -> dict`: 프롬프트와 답을 **따로** 토큰으로 바꿔 잇고, 프롬프트는 라벨 -100, 답과 `<|im_end|>`는 학습한다. 특수 토큰을 자동으로 더하지 않는다
- `id_token_mask(tokenizer, answer) -> list[bool]`: 답에서 `"product_id": "…"`의 값에 걸친 토큰
- `plan_steps(n_items, tokens_per_epoch, tokens_per_second, hours_left) -> dict`: 1.2배 여유로 2바퀴, 1바퀴, 들어가는 만큼 중에서 고른다. 1,000토큰/초보다 느리면 최대 1바퀴
- `should_abort(losses: list[float]) -> str | None`: NaN·inf거나, 40걸음 이상이고 최근 20걸음 평균이 처음 20걸음의 2배를 넘을 때만
- `last_complete_checkpoint(out: Path) -> Path | None`: 끝까지 쓴 표시가 있는 마지막 저장본

**`preflight`:** ① 빈 GPU 메모리 42GB 이상(작은 모델 연습은 `--min-free-gb`로 낮춘다) ② `flash-linear-attention`과 `causal-conv1d`를 불러올 수 있다 ③ 자료 해시가 `manifest.json`과 같다 ④ 16,384토큰을 넘는 문항 수(빼고 센다) ⑤ 학습되는 변수에 `visual`이 없고, 32층 모두에 LoRA가 붙었다(`linear_attn`과 `self_attn` 양쪽) ⑥ 가장 긴 문항으로 3걸음과 오차 재기 1번, 최대 메모리 ⑦ 진짜 자료 5걸음, 초당 토큰 ⑧ 저장하고 새 프로세스에서 이어 돌기 ⑨ `plan_steps` 결과. 모두 `preflight.json`에 쓰고 하나라도 실패하면 종료 코드 1.
**`train`:** 통과한 `preflight.json`이 없으면 시작하지 않는다. 걸음마다 `log.jsonl`에 쓴다. 저장할 때마다 `tune`의 전체 오차와 상품 번호 오차를 따로 재서 `eval.jsonl`에 쓴다. 끝나면 상품 번호 오차가 가장 낮은 저장본과 마지막 저장본, 설정용 5문항의 답(온도 0)을 `final/`에 모은다. 자료 내용은 로그에 쓰지 않는다.
**`run.sh`:** tmux 안에서 `preflight` 뒤 성공하면 `train`을 이어 켠다.

- [ ] 실패하는 테스트: 위 순수 함수 다섯 개(가짜 토크나이저). torch 없이 `import finetune.train`이 된다. 구현 → 전체 테스트 → 커밋 `feat: 사전 시험을 통과해야 시작하고 끊겨도 이어 도는 LoRA 학습 프로그램`

### Task 4: 합치기와 변환

**Files:** Create `finetune/merge.py`, `finetune/export.sh`, `finetune/Modelfile.template`, `tests/finetune/test_merge.py`

**Produces:**
- `python finetune/merge.py --base DIR --adapter DIR --out DIR [--expect-zero]`: 학습 때와 같은 모델 종류로 CPU에서 합친다. LoRA 조각이 하나라도 안 붙으면 실패. 합친 뒤 값이 바뀐 텐서 수를 세서, `--expect-zero`면 0이어야 하고 아니면 LoRA가 붙은 층 모두에서 바뀌어야 한다. 토크나이저와 `chat_template.jinja`는 원본 것을 복사한다
- `python finetune/merge.py --make-zero-adapter --base DIR --out DIR`: 같은 대상에 효과 0인 LoRA를 만든다
- `export.sh MERGED_DIR NAME`: `convert_hf_to_gguf.py --no-mtp --outtype bf16` → `llama-quantize Q4_K_M` → `ollama create NAME`. 중간 파일은 다음 단계가 성공하면 지운다. 빈 공간이 45GB보다 적으면 시작하지 않는다
- `Modelfile.template`: `FROM`, `TEMPLATE {{ .Prompt }}`, `RENDERER qwen3.5`, `PARSER qwen3.5`, `PARAMETER top_k 20`, `top_p 0.95`, `presence_penalty 1.5`, `temperature 1`

- [ ] 실패하는 테스트: 조각 이름 맞추기 함수와 바뀐 텐서 판정 함수(작은 numpy 배열). 구현 → 전체 테스트 → 커밋 `feat: 학습 결과를 합치고 Ollama 모델로 바꾸는 도구`

### Task 5: 연습과 안내서 (진행자)

- [ ] `generate`를 5문항으로 시험하고 속도를 잰 뒤, 조건 추출(`eval.score --set train|tune --extract-only`)과 `generate`를 밤새 돌린다
- [ ] `judge-check`: 20쌍 중 17개 이상, 엉뚱한 근거 10개 중 8개 이상이면 심판을 쓴다. 못 미치면 쓰지 않고 그렇게 적는다
- [ ] WSL에서 0.8B로 `preflight` → `train`(8문항) → `merge` → `export` → `eval.score` 5문항까지 끝까지 돌린다
- [ ] 9B 원본을 받아 효과 0 LoRA로 `merge --expect-zero` → `export` → 형식 강제와 렌더 확인 → 개발용 200문제 채점("전" 점수)
- [ ] `docs/finetune-runbook.md`: 서버에서 할 일을 명령 순서대로. 작성자가 직접 할 것(비밀번호, 접속)을 구분한다
