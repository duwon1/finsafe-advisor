# 파인튜닝 실행 안내서

| 버전 | 날짜 | 상태 | 바뀐 점 |
| --- | --- | --- | --- |
| v1.1 | 2026-12-24 | 사용 중 | 6장 추가: 학습부터 채점까지 자동으로 잇기 |
| v1.0 | 2026-12-24 | 사용 중 | 버전 관리를 시작한 판 |

설계와 판정 기준은 `docs/specs/2026-12-22-finetune-run-plan.md`에 있다. 여기에는 명령만 순서대로 적는다. 서버 주소와 계정은 적지 않는다.

- **서버의 파일은 모두 폴더 하나(`$FINSAFE`)에 둔다.** 다른 사람 것과 섞이지 않고, 끝나면 이 폴더만 지우면 된다.
- 비밀번호 입력과 로그인은 작성자가 직접 한다.
- `python -m` 명령은 저장소 폴더에서, `AIHUB_DATA_DIR`과 `EXAM_DIR`이 정해진 채로 돌린다.
- **2026-12-22부터 자료 만들기, 학습, 변환, 채점을 모두 서버에서 한다** (작성자 결정. 데스크톱은 다른 데 쓴다). 2026-12-23부터 데스크톱을 거치지 않고 노트북에서 서버로 바로 붙는다.
- 학원 서버는 밤에 꺼진다(12/22 21:48에 꺼지고 12/23 08:52에 켜짐). 학습은 밤 9시 전에 저장하고 끝나게 한다. 학습은 약 18분마다, 채점은 문제마다 저장돼 꺼져도 이어 돌 수 있다.

## 1. 학습 자료 만들기

```bash
python -m eval.score --set train --extract-only      # 조건 뽑기. tune도 한 번
python -m finetune.build judge-check                 # 뜻 확인을 써도 되는지 먼저 잰다
python -m finetune.build generate --set train --workers 8   # 이유 문장 쓰기. tune도 한 번
python -m finetune.build finalize --set train --judge --workers 8
python -m finetune.build audit                       # manifest.json이 여기서 생긴다
```

- 검증 폴더는 서버로 옮기지 않는다. 대신 질문의 해시만 담은 `EXAM_DIR/validation.sha256`(한 줄에 하나, `finetune.build.question_hash`)을 두면 audit이 그것으로 겹침을 본다.
- 끊기면 같은 명령을 다시 돌린다. 한 문항은 이어서 만들어진다.
- 켜져 있지 않은데 "이미 돌고 있다"고 하면 `EXAM_DIR/sft/build.lock`을 지운다.
- 작성자가 `EXAM_DIR/sft/review10.md`의 10개를 읽는다. 학습용이 1,200개보다 적으면 멈추고 원인을 본다.

## 2. 서버 준비 (GPU를 쓰지 않는다)

```bash
export WORK_DIR=$FINSAFE FT_ENV=$FINSAFE/env
bash code/finetune/server/setup.sh
export CC=...      # 서버에 C 컴파일러가 없으면 폴더 안에 설치한 gcc의 경로. 학습을 켤 때도 정한다
cd models/Qwen3.5-9B && sha256sum -c ../../code/finetune/base-9b.sha256
```

`data/sft`에는 `train.sft.jsonl`, `tune.sft.jsonl`, `manifest.json` 세 개만 올린다.

## 3. 사전 시험과 본 학습

```bash
nvidia-smi                       # 빈 메모리가 42GB 이상인지, 다른 사람이 쓰는지 본다
export CUDA_VISIBLE_DEVICES=0
bash code/finetune/server/run.sh data/sft models/Qwen3.5-9B out/run1 7   # 마지막 숫자는 쓸 수 있는 시간
```

- 자료를 만들 때 켠 우리 Ollama는 먼저 끈다. 안 끄면 빈 메모리 확인에 걸린다.
- 사전 시험이 떨어지면 시작하지 않는다. `out/run1/preflight.json`에 이유가 있다. 고친 뒤에는 `out/run1/deadline`을 지우고 다시 켠다.
- **사람이 볼 것:** 첫 오차가 1보다 크거나, 빠른 계산 도구의 오차(`fast_kernels`)가 2%를 넘으면 멈추고 본다. 프로그램은 이 정도로는 멈추지 않는다.
- 진행: `tail -f out/run1/console.log`. 저장하고 멈추기: `kill -TERM -- -$(cat out/run1/run.pid)`. 이어 돌리기: 같은 명령.
- 학습이 도는 동안에는 채점하지 않는다. GPU 한 장을 같이 쓰면 메모리가 모자라 꺼질 수 있다.

## 4. 합치기와 변환

```bash
python finetune/merge.py --base 원본폴더 --adapter final/best --out 합친폴더 --base-sha256 finetune/base-9b.sha256
bash finetune/export.sh 합친폴더 ft-best-9b
```

리눅스 서버에서는 `LLAMA_SRC`, `LLAMA_BIN`, `LLAMA_PYTHON`, `OLLAMA`, `OLLAMA_MODELS`를 먼저 정한다(`export.sh` 머리말).

`final/best`와 `final/last`의 걸음 수가 같으면(`final/summary.json`) 한 번만 한다.

## 5. 채점과 판정

```bash
python -m eval.score --set dev  --name zero --model ft-zero-9b      # "전". 학습 전에 재 둔다
python -m eval.score --set tune --name best --model ft-best-9b      # last도 한 번. 높은 쪽 하나를 고른다
python -m eval.score --set dev  --name after --model 고른모델        # 딱 한 번
```

"전"과 "후"는 같은 컴퓨터, 같은 Ollama 설정(`OLLAMA_NUM_PARALLEL=1`)으로 잰다. 그래픽 메모리가 넘치면 멈추지는 않지만 수십 배 느려지므로 `nvidia-smi`로 남은 메모리를 본다.

## 6. 자동으로 이어 하기

Gemma 학습은 3~5장의 일을 사람이 켜지 않아도 이어진다. 순서와 규칙은 [학습 자동 이어 하기](specs/2026-12-24-auto-training.md)에 있다. `finetune/server/auto.sh`가 1분마다 `finetune/auto.py`를 불러 할 일을 하나씩 한다.

```bash
bash code/finetune/server/auto.sh                 # 켜기. 상태를 한 줄로 알리고 바로 돌아온다. 여러 번 불러도 하나만 돈다
$FT_ENV/bin/python code/finetune/auto.py report   # 상태만 보기. 아무것도 바꾸지 않는다
touch $FINSAFE/logs/auto/pause                    # 쉬기. 도는 학습(training)은 저장하고 멈춘다
rm $FINSAFE/logs/auto/pause                       # 이어 하기
```

- **상태:** `logs/auto/RUNS.md` 맨 위에 지금 하는 일과 남은 일이 있다. 일어난 일은 `logs/auto/events.jsonl`에 한 줄씩 쌓인다.
- **밤:** 21:40에 저장하고 모두 끈 뒤 루프도 멈춘다. 다음 날 `auto.sh`를 다시 불러야 이어진다. PC의 예약 작업이 이 일을 한다.
- **쉬기:** 도는 변환과 채점은 끝까지 하고, 그다음 일을 켜지 않는다.
- **실패:** 같은 자리에서 다섯 번 실패하면 그 일을 접고 다음으로 간다. 까닭은 `out/학습이름/console.log`, `logs/auto_start.log`, `logs/auto_*.log`에서 본다. 고친 뒤 쉬었다가 이어 하면 실패 횟수를 처음부터 센다.
- **학습 더하기:** `finetune/auto.py`의 `RUNS`에 이름과 학습률(learning rate) 한 줄을 더하고 서버의 파일을 바꾼다. 다음 1분부터 새 목록을 쓴다. 이미 "모두 끝"이었으면 `auto.sh`를 다시 부른다.
- **기한과 밤 시각:** 같은 파일 맨 위의 `DEADLINE`, `LAST_START`, `NIGHT`, `MORNING`을 고친다. 이미 도는 학습은 켤 때의 기한을 따르고, 다음에 켤 때부터 새 기한을 쓴다.

기록은 PC에서 이렇게 가져온다. 숫자가 든 파일만 가져오고, 접속이 안 되면 가져와 둔 것을 그대로 둔다.

```powershell
powershell -ExecutionPolicy Bypass -File finetune\server\pull_records.ps1 -SshHost 접속이름 -Destination 기록을둘폴더
```

## 7. 끝나면

쓸 모델과 점수 파일을 노트북의 저장소 밖 폴더로 복사하고 열리는지 확인한 뒤, 서버의 `$FINSAFE` 폴더를 지운다.
