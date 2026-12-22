#!/usr/bin/env bash
# 사전 시험을 하고, 통과하면 이어서 본 학습을 한다. tmux 안에서 돌아 접속이 끊겨도 멈추지 않는다.
#
#   bash run.sh 자료폴더 모델폴더 결과폴더 시간 [train.py에 더 줄 것]
#   연습: bash run.sh ~/sft ~/models/Qwen3.5-0.8B ~/out-smoke 2 --smoke --min-free-gb 5
#
# 시간은 사전 시험까지 합친 것이다. 끊기면 같은 명령을 다시 돌린다. 통과한 사전 시험은 다시 하지 않는다.
set -euo pipefail

SESSION=finetune
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [ "${1:-}" != "--inside" ]; then
    if [ $# -lt 4 ]; then
        echo "쓰는 법: bash run.sh 자료폴더 모델폴더 결과폴더 시간 [--smoke --min-free-gb 5]" >&2
        exit 2
    fi
    PYTHON=${FT_ENV:-$HOME/finetune-env}/bin/python
    [ -x "$PYTHON" ] || { echo "학습 환경이 없다. setup.sh를 먼저 돌린다: $PYTHON" >&2; exit 1; }
    DATA=$(cd "$1" && pwd)
    MODEL=$(cd "$2" && pwd)
    mkdir -p "$3"
    OUT=$(cd "$3" && pwd)
    HOURS=$4
    shift 4
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        echo "이미 돌고 있다. 보기: tmux attach -t $SESSION" >&2
        exit 1
    fi
    tmux new-session -d -s "$SESSION" \
        "$(printf '%q ' bash "$HERE/run.sh" --inside "$PYTHON" "$DATA" "$MODEL" "$OUT" "$HOURS" "$@")"
    echo "켰다. 끝나면 tmux 창은 저절로 닫힌다."
    echo "  보기:       tmux attach -t $SESSION   (나오기: Ctrl-b 다음 d)"
    echo "  기록:       tail -f $OUT/console.log"
    echo "  저장하고 멈추기: tmux 창 안에서 Ctrl-c"
    exit 0
fi

shift
PYTHON=$1 DATA=$2 MODEL=$3 OUT=$4 HOURS=$5
shift 5
STARTED=$(date +%s)
# 멈추라는 신호에 tee가 먼저 죽으면 학습이 저장하기 전에 출력 오류로 죽는다
exec > >(trap '' INT TERM HUP; exec tee -a "$OUT/console.log") 2>&1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
echo "=== $(date '+%F %T') 시작, $HOURS시간"

if grep -q '"passed": true' "$OUT/preflight.json" 2>/dev/null; then
    echo "사전 시험은 이미 통과했다"
else
    "$PYTHON" "$HERE/../train.py" preflight --data "$DATA" --model "$MODEL" --out "$OUT" --hours "$HOURS" "$@"
fi
LEFT=$(awk -v hours="$HOURS" -v used="$(($(date +%s) - STARTED))" 'BEGIN { printf "%.3f", hours - used / 3600 }')
CODE=0
"$PYTHON" "$HERE/../train.py" train --data "$DATA" --model "$MODEL" --out "$OUT" --hours "$LEFT" "$@" || CODE=$?
echo "=== $(date '+%F %T') 끝, 종료 코드 $CODE (0 끝까지 돎, 1 실패, 3 신호를 받아 멈춤)"
exit "$CODE"
