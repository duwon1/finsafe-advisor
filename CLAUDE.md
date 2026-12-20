# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트

금소법 안전장치를 갖춘 금융상품 추천 에이전트. 2026-12-29 발표용 개인 미니 프로젝트다.
Python, FastAPI, LangGraph, Gradio, Ollama(데스크톱 RTX 3070의 로컬 Qwen3.5-9B 4비트), pytest.

- 무엇을 왜 만드는지: `docs/specs/2026-12-18-finance-recommendation-design.md`
- 어디까지 했는지: `docs/mini-project-checklist.md`

## 명령

```bash
pip install -e ".[dev]"                              # 설치
pytest                                               # 전체 테스트 (실제 Ollama 테스트는 건너뜀)
pytest tests/rules/test_suitability.py -v            # 파일 하나
RUN_OLLAMA_TESTS=1 pytest -m ollama -v               # 실제 Ollama 확인 (작성자 PC)
$env:RUN_OLLAMA_TESTS=1; pytest -m ollama -v         # 위와 같음 (데스크톱 PowerShell)
python -m agents.run --customer C-A --demo           # 가상 고객 A의 시연 질문 돌려 보기 (작성자 PC)
python tools/inspect_schema.py <데이터 폴더>          # 데이터 구조만 출력 (작성자 PC)
```

## 구조

처리 순서: 조건 추출(LLM) → 적합성 검사(코드) → 추천(LLM) → 사실 검증(코드) → 판단 기록(코드) → 고객 승인.

- LLM은 질문에서 목적, 기간, 금액을 뽑고 추천 이유를 쓴다. 적합한지, 설명이 맞는지는 코드가 판정한다.
- 고객 위험 성향은 고객 프로필 필드에서 읽는다. 없으면 추천을 보류하고 진단을 요청한다.
- 적합성 검사가 추천보다 먼저 돌고, 추천 LLM은 검사를 통과한 후보만 받는다. 기준선 A(LLM 단독)는 모든 후보를 받는다.
- LLM은 Ollama 로컬 모델이다. 판단 기록은 JSON 파일로 저장한다.
- AI Hub 데이터는 레포 밖에 있고, 코드는 환경 변수 `AIHUB_DATA_DIR`의 경로에서 읽는다. 개발과 테스트는 `fixtures/`의 가상 고객과 가상 상품으로 한다.
- 폴더: `core/`(모델, 가상 데이터 읽기), `rules/`(적합성, 사실 검증), `agents/`(추출, 추천, 흐름, 실행 명령), `app/`(판단 기록). `eval/`(평가셋, 지표, 기준선)과 서버, 화면은 2/3, 3/3 계획서에서 만든다.

## 작업 방식

- 브랜치: 기능은 `feat/기능명`, 버그는 `fix/버그명`. PR로 `main`에 병합한다.
- 커밋 메시지: `feat:`, `fix:`, `docs:`, `style:`, `refactor:` 중 하나로 시작하고, 무엇을 왜 바꿨는지 한 줄로 쓴다.
- PR 설명: 무엇을 만들었는지, 왜 이렇게 했는지, 다른 방법은 무엇이었는지. 매일 16시 코드 리뷰에서 그대로 설명한다.
- 순서: 설계 승인 → 계획서(`docs/superpowers/plans/`) → 계획서 승인 → 테스트 먼저 → 구현 → 리뷰.
- 적합성 대응표, 금지 표현 목록처럼 법이나 기준에서 온 값에는 출처를 주석으로 적는다.

## 헷갈리기 쉬운 곳

- 설계 문서는 `docs/superpowers/specs/`가 아니라 `docs/specs/`에 있다.
- 라벨의 `product_names`는 배열이 아니라 JSON 문자열이다. `json.loads`로 푼다.
- 라벨에는 투자성향 필드와 후보 상품 목록이 없다. 상품데이터, 소비자데이터와 연결해야 한다.
- `fixtures/`의 상품과 고객 필드 이름은 임시다. 실제 필드를 확인하면 바뀐다.
- 시스템 C의 적합성 위반률 0%는 설계상 당연한 값이다.
- `.superpowers/sdd/`의 리뷰 기록은 자동으로 지워진다. 요약은 `docs/process/`에 옮겨 둔다.
