# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 응답 언어

- 모든 답변을 한국어로 쓴다. 진행 상황 메모, 요약, 질문, 커밋 메시지, PR 설명, 문서, 코드 주석도 한국어다.
- 코드 식별자, 명령어, 파일 경로, 오류 메시지 원문은 그대로 둔다.

## 프로젝트

금소법 안전장치를 갖춘 금융상품 추천 에이전트. 2026-12-29 발표용 개인 미니 프로젝트다.
Python 3.11+, pydantic 2, LangGraph, Ollama(로컬 `qwen3.5:9b`, 4비트, 생각 모드 끔), pytest. FastAPI와 Gradio는 3/3 계획서에서 넣는다.

- 순서와 어디까지 했는지: `docs/mini-project-checklist.md`
- 무엇을 왜 만드는지: `docs/specs/2026-12-18-finance-recommendation-design.md` (설계가 최종 기준). 검색, 평가 문제, 파인튜닝의 세부 설계는 `docs/specs/`의 날짜가 더 늦은 문서에 있다
- 어떻게 만드는지: `docs/superpowers/plans/` (추천 흐름, 검색, 평가 문제, 파인튜닝 준비 완료. 비교 평가와 상담 화면은 예정)
- 발표에서 약속한 것: `docs/proposal.md` (2026-12-22에 제출한 기획서의 원본. PDF는 `tools/build_proposal.py`로 만든다)
- 잰 결과와 알려진 한계: `docs/process/`

## 문서 순서대로 진행하기

문서가 먼저, 코드가 나중이다.

1. **시작할 때:** 체크리스트에서 아직 안 끝난 맨 앞 항목을 찾고, 그 항목의 설계 문서와 계획서를 읽는다. 작성자가 다른 일을 시키면 그 일이 먼저다.
2. **하는 동안:** 체크리스트와 계획서의 순서를 지킨다. 순서를 바꾸는 편이 나으면 이유를 말하고, 체크리스트를 고친 뒤 바꾼 순서로 간다.
3. **바꿀 것이 생기면:** 관련 문서를 모두 고쳐 커밋하고 나서 코드를 고친다. 설계 → 계획서 → 체크리스트 순으로 고치고, 바꾼 날짜와 이유를 한 줄 남긴다.
   - 목표, 채택 기준, 일정이 달라지는 변경은 문서에 적기 전에 작성자에게 승인받는다.
   - 기획서와 달라지면 `docs/proposal.md`도 고치고 작성자에게 알린다. 제출본(PDF)은 작성자가 말할 때만 다시 낸다.
4. **문서끼리 다르면:** 작성자가 가장 최근에 한 결정이 맞다. 결정이 없으면 날짜가 늦은 설계 문서를 따른다. 틀린 쪽을 고친 뒤 진행한다.
5. **끝나면:** 테스트나 실제 실행으로 확인한 항목만 체크하고, 같은 커밋에 넣는다. 일부만 끝났으면 남은 것을 적는다.

## 명령

노트북(Windows)에서는 저장소의 `.venv`를 쓴다. Bash 도구에서 맨 `python`은 동작하지 않는다.

```bash
.venv/Scripts/python.exe -m pip install -e ".[dev]"            # 설치
.venv/Scripts/python.exe -m pytest -W error                     # 전체 테스트 (경고 0이 기준, 실제 Ollama 테스트는 건너뜀)
.venv/Scripts/python.exe -m pytest tests/rules/test_suitability.py -v   # 파일 하나
.venv/Scripts/python.exe -m pytest tests/rules/test_fact_check.py -k hanja -v   # 테스트 일부
```

학습과 채점은 학원 GPU 서버에서 하고, 노트북에서 서버로 바로 붙는다(`docs/finetune-runbook.md`). 실제 상품 검색(색인, bge-m3)은 데스크톱에 있다. AI Hub 데이터 원본은 데스크톱과 노트북의 저장소 밖 폴더에 있다. 아래는 실제 모델이 있는 곳에서 쓰는 명령이다.

```powershell
$env:RUN_OLLAMA_TESTS=1; pytest -m ollama -v       # 실제 Ollama 확인
python -m agents.run --customer C-A --demo          # 가상 고객 A의 시연 질문 돌려 보기
python -m agents.run --customer C-B --question "..." # 질문 하나
python tools/inspect_schema.py <데이터 폴더>         # AI Hub 데이터의 필드 이름과 집계만 출력
python -m search.build [--out 색인.npz]             # 상품 색인 만들기 (집계 숫자만 출력)
python -m agents.run --customer C-A --question "..." --catalog  # AI Hub 상품 + 검색으로 상담 (작성자만)
python -m eval.condition_check                      # 지어낸 질문 36개로 조건 추출과 후보 일치 확인
python -m eval.exam build                           # 고정 평가 문제 만들기 (한 번만. 있으면 덮어쓰지 않음)
python -m eval.score --set dev --name before [--model M]   # 채점. 끊기면 같은 명령으로 이어 돈다
python -m eval.service shortlist --set dev          # 서비스 전체 측정 1: 저장된 조건으로 문항별 후보 목록 만들기 (색인이 있는 컴퓨터)
python -m eval.service run --set dev --name N --model M   # 서비스 전체 측정 2: 실제 상담 흐름으로 적합, 조건 일치, 근거 재기 (추천 모델이 있는 컴퓨터)
# 환경 변수: OLLAMA_MODEL(조건 추출), RECOMMEND_MODEL(상품 추천. 없으면 OLLAMA_MODEL과 같다. 파인튜닝한 모델은 여기에만 쓴다),
#   AIHUB_DATA_DIR(데이터 폴더), PRODUCT_INDEX_PATH(색인 .npz, 저장소 밖), OLLAMA_EMBED_MODEL(기본 bge-m3), EXAM_DIR(평가 문제와 점수, 저장소 밖)
```

Ollama 서버는 데스크톱을 재부팅하면 꺼진다. 쓰기 전에 `http://127.0.0.1:11434/api/version`이 응답하는지 본다.

## 구조

LLM은 조건 추출과 추천 문장 작성을 한다. 투자성향에 맞는 등급인지와 근거가 상품 정보에 있는지는 `rules/`의 순수 함수가 확인한다.

2026-12-23 결정: 이유가 맞는지는 LLM이 상품 정보를 다시 읽고 스스로 판단해 고치고, 코드는 등급과 근거만 지킨다. 설계는 `docs/specs/2026-12-23-self-judging-chat-design.md`. 판단 모델을 넘기지 않으면 예전 흐름 그대로다.

- **흐름:** `agents/flow.py`의 `consult()`가 LangGraph로 `check_risk → extract → suitability → (retrieve) → select → verify`를 잇는다. `retrieve`는 `retriever`를 줄 때만 있다. 노드가 상태에 `status`를 넣으면 거기서 끝난다. 결과 상태는 `추천 / 추가 질문 / 진단 요청 / 추천 없음 / 오류`다(`core/models.py`의 `Status`).
  - 위험 성향이 없으면 LLM을 부르지 않고 `진단 요청`으로 끝난다.
  - 목적, 기간, 금액이 모두 없으면 `추가 질문`, 적합한 후보가 없으면 추천 LLM을 부르지 않고 `추천 없음`이다.
- **LLM 경계:** 모든 LLM 호출은 `agents/llm.py`의 `LLM.chat_json(system, user, schema)` 하나로만 한다.
  - 테스트는 `FakeLLM`(미리 넣은 응답을 순서대로 돌려줌, 재시도 없음)을 쓴다. 실제 서버를 부르는 테스트는 `@pytest.mark.ollama`를 단다.
  - `OllamaLLM`은 JSON 스키마 강제, `think=False`, 온도 0이다. 형식이 틀리면 한 번 다시 묻고, 또 틀리면 `LLMOutputError`를 내고 흐름은 `오류`로 끝난다.
  - 연결 오류처럼 형식 오류가 아닌 예외는 그대로 올라온다.
- **적합성 먼저:** 추천 LLM은 적합성 검사를 통과한 후보만 본다. 사실 검증도 같은 통과 목록을 쓰므로, 지어낸 ID나 제외된 상품은 `후보에 없는 상품`으로 빠진다. 기준선 A(LLM 단독, 2/3)는 `build_recommend_prompt(..., conditions=None, ...)`로 모든 후보를 받는다.
- **후보 순서:** `search/shortlist.py`가 적합성을 통과한 상품을 고객이 말한 조건(상품 종류, 위험 선호)에 맞는 개수 → 질문과의 유사도 순으로 세우고, 펀드마다 하나만 남긴다. 새 두 조건은 추천 프롬프트에 넣지 않는다.
- **평가:** `eval/exam.py`가 만든 문제 파일은 고정이다. `eval/score.py`는 실제 `recommend()`와 `fact_check()`를 부르고, 점수 줄마다 문제 파일 해시와 코드 지문을 남긴다. 파인튜닝 판정이 끝날 때까지 프롬프트, `NUM_CTX`, `DESCRIPTION_LIMIT`, `rules/fact_check.py`를 바꾸면 전후 비교가 깨진다.
- **사실 검증 순서:** 추천 이유 문장마다 인용 → 숫자 → 금지 표현 → 한자 순으로 보고, 처음 걸린 사유로 그 문장을 지운다. 남은 문장이 없는 추천은 뺀다.
- **숫자 대조 규칙:** 허용 숫자는 `extract_numbers()`와 같은 정규형(쉼표 없음, 소수 끝 0 정리)이어야 한다. 흐름은 질문과 추출 조건(`condition_numbers`), 고객 나이를 허용한다. 상품 이름과 후보 ID는 숫자를 세기 전에 지운다.
- **판단 기록:** 노드마다 `DecisionLog`에 한 줄씩 남기고, `consult()`는 `result.log`에 담아 돌려줄 뿐 저장하지 않는다. 파일 저장은 `agents/run.py`가 `DECISION_LOG_DIR`(기본 `logs/decisions`)에 한다. `approval`은 상태가 `추천`일 때만 `대기`다.
- **데이터:** 개발과 테스트는 `fixtures/`의 가상 고객 4명, 가상 상품 12개로 한다. AI Hub 데이터를 읽는 코드는 경로를 환경 변수 `AIHUB_DATA_DIR`에서 받는다.

## 작업 방식

- 브랜치: 기능은 `feat/기능명`, 버그는 `fix/버그명`. PR로 `main`에 병합한다. 병합은 작성자가 한다.
- push와 PR은 변경 목록을 작성자에게 보여 주고 승인받은 뒤에 한다.
- 커밋 메시지: `feat:`, `fix:`, `docs:`, `style:`, `refactor:` 중 하나로 시작하고, 무엇을 왜 바꿨는지 한 줄로 쓴다.
- PR 설명: 무엇을 만들었는지, 왜 이렇게 했는지, 다른 방법은 무엇이었는지. 매일 16시 코드 리뷰에서 그대로 설명한다.
- 기능 하나의 순서: 설계 승인 → 계획서 → 계획서 승인 → 테스트 먼저 → 구현 → 리뷰.
- 적합성 대응표, 금지 표현 목록처럼 법이나 기준에서 온 값에는 출처를 주석으로 적는다.
- 사람이 보는 문구(제외 사유, 안내 메시지, 판단 기록)는 한국어다.

## 헷갈리기 쉬운 곳

- 인용 대조는 띄어쓰기와 따옴표만 무시한다. 마침표와 쉼표까지 무시하면 1.5%와 15%가 같아진다.
- 설계 문서는 `docs/superpowers/specs/`가 아니라 `docs/specs/`에 있다.
- 금지 표현 검사(`rules/fact_check.py`의 `find_banned`)는 정규식이 섬세하다. "원금이 보장되지 않습니다" 같은 바른 위험 고지는 지우면 안 된다. 동작을 바꿀 때는 `tests/rules/test_fact_check.py`의 parametrize 목록에 지킬 문장과 잡을 문장을 먼저 넣는다.
- 라벨(`02.라벨링데이터`)에는 위험 성향 필드도 후보 상품 목록도 없다. 정답 `product_names`(배열)는 원천 상품의 `product_name`과 이름으로 잇는다. 위험 성향은 "투자성향 및 조건기반형" 라벨 질문의 5단계 단어로만 알 수 있고, 소비자 데이터와 잇는 키는 없다. 자세한 확인 결과는 설계 문서 12장.
- 증권 상품의 `risk_grade`는 "2등급(높은위험)" 같은 글이다. 보험 상품에는 위험등급 필드가 없다.
- `fixtures/`의 상품과 고객 필드 이름은 임시다. 실제 필드를 확인하면 바뀐다.
- 시스템 C의 적합성 위반률 0%는 설계상 당연한 값이다. 성과로 내세우지 않는다.
- 이 저장소는 공개다. 데스크톱과 서버의 접속 정보, 개인 이메일, 실제 데이터 레코드를 커밋하지 않는다. 커밋 작성자는 GitHub noreply 주소다.
- `.superpowers/sdd/`의 리뷰 기록은 자동으로 지워진다. 요약은 `docs/process/`에 옮겨 둔다.
