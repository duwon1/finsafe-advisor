#!/usr/bin/env bash
# 사전 시험을 하고, 통과하면 이어서 본 학습을 한다. tmux 안에서 돌아 접속이 끊겨도 멈추지 않는다.
#
#   bash run.sh 자료폴더 모델폴더 결과폴더 시간 [train.py에 더 줄 것]
#   연습: bash run.sh ~/sft ~/models/Qwen3.5-0.8B ~/out-smoke 2 --smoke --min-free-gb 5
#
# 시간은 사전 시험까지 합친 것이다. 처음 켤 때 끝나는 시각을 결과폴더/deadline에 적는다.
# 끊기면 같은 명령을 다시 돌린다. 끝나는 시각은 그대로라 이때 준 시간은 무시하고, 통과한 사전 시험은 다시 하지 않는다.
# 시간을 새로 받았으면 결과폴더/deadline을 지우고 켠다.
# GPU 메모리가 모자라 멈추면 5분 뒤에 다시 켜기를 3번까지 하고, 그래도 안 되면 있는 저장본만 final/에 모은다.
set -euo pipefail

SESSION=finetune
MIN_HOURS=0.3   # 이보다 적게 남으면 모델을 불러와 마무리하기에도 모자란다
RETRIES=3
RETRY_WAIT=300
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

hours_left() { awk -v end="$END" -v now="$(date +%s)" 'BEGIN { printf "%.3f", (end - now) / 3600 }'; }
collect_command() {
    echo "있는 저장본만 final/에 모으려면:"
    printf '  '; printf '%q ' "$PYTHON" "$HERE/../train.py" collect --data "$DATA" --model "$MODEL" --out "$OUT"; echo
}
at_least() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'; }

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
    if [ -e "$OUT/deadline" ]; then
        grep -qxE '[0-9]+' "$OUT/deadline" || { echo "$OUT/deadline이 깨졌다. 지우고 다시 켠다" >&2; exit 1; }
        echo "이어 켠다. 끝나는 시각은 처음 정한 그대로라 이번에 준 ${HOURS}시간은 무시한다."
        echo "시간을 새로 받았으면 $OUT/deadline을 지우고 켠다."
        END=$(cat "$OUT/deadline")
    else
        if ! [[ $HOURS =~ ^[0-9]+([.][0-9]+)?$ ]] || ! at_least "$HOURS" "$MIN_HOURS"; then
            echo "시간은 $MIN_HOURS 이상의 숫자여야 한다: $HOURS" >&2
            exit 2
        fi
        END=$(awk -v hours="$HOURS" -v now="$(date +%s)" 'BEGIN { printf "%d", now + hours * 3600 }')
    fi
    LEFT=$(hours_left)
    echo "끝나는 시각 $(date -d "@$END" '+%F %T'), 남은 시간 ${LEFT}시간"
    if ! at_least "$LEFT" "$MIN_HOURS"; then
        echo "${MIN_HOURS}시간도 안 남아 켜지 않는다. 시간을 새로 받았으면 $OUT/deadline을 지우고 켠다" >&2
        collect_command >&2
        exit 1
    fi
    tmux new-session -d -s "$SESSION" \
        "$(printf '%q ' bash "$HERE/run.sh" --inside "$PYTHON" "$DATA" "$MODEL" "$OUT" "$END" "$@")"
    echo "켰다. 끝나면 tmux 창은 저절로 닫힌다."
    echo "  보기:       tmux attach -t $SESSION   (나오기: Ctrl-b 다음 d)"
    echo "  기록:       tail -f $OUT/console.log"
    echo "  저장하고 멈추기: tmux 창 안에서 Ctrl-c"
    exit 0
fi

shift
PYTHON=$1 DATA=$2 MODEL=$3 OUT=$4 END=$5
shift 5
# 여기까지 왔으면 켜진 것이다. 켜지 못했을 때 시간이 정해져 버리지 않게 이제 적는다
if [ ! -e "$OUT/deadline" ]; then
    echo "$END" > "$OUT/deadline.tmp"
    mv "$OUT/deadline.tmp" "$OUT/deadline"
fi
# 멈추라는 신호에 tee가 먼저 죽으면 학습이 저장하기 전에 출력 오류로 죽는다
exec > >(trap '' INT TERM HUP; exec tee -a "$OUT/console.log") 2>&1
export PYTHONUNBUFFERED=1 PYTHONUTF8=1

program() {
    local command=$1
    shift
    "$PYTHON" "$HERE/../train.py" "$command" --data "$DATA" --model "$MODEL" --out "$OUT" --hours "$(hours_left)" "$@"
}

# 기다리는 동안에는 신호를 바로 알아채게 sleep을 뒤에서 돌리고 wait로 기다린다
wait_or_stop() {
    STOPPED=
    trap 'STOPPED=1; kill "$!" 2>/dev/null || true' INT TERM HUP   # sleep을 죽여야 wait 직전에 온 신호도 바로 듣는다
    sleep "$RETRY_WAIT" &
    wait "$!" || true
    trap - INT TERM HUP
    [ -n "$STOPPED" ] || return 0
    echo "기다리다 멈추라는 신호를 받았다. 같은 명령으로 이어 돈다. 끝나는 시각은 처음 정한 그대로다"
    collect_command
    exit 3
}

echo "=== $(date '+%F %T') 시작, 남은 시간 $(hours_left)시간"
if grep -q '"passed": true' "$OUT/preflight.json" 2>/dev/null; then
    echo "사전 시험은 이미 통과했다"
else
    program preflight "$@"
fi

TRIED=0
while :; do
    CODE=0
    program train "$@" || CODE=$?
    [ "$CODE" -eq 4 ] || break
    if [ "$TRIED" -lt "$RETRIES" ] && at_least "$(hours_left)" "$MIN_HOURS"; then
        TRIED=$((TRIED + 1))
        echo "GPU 메모리가 모자랐다. $((RETRY_WAIT / 60))분 뒤 다시 켠다 ($TRIED/$RETRIES)"
        wait_or_stop
        at_least "$(hours_left)" "$MIN_HOURS" && continue
    fi
    echo "더 켜지 않고 있는 저장본만 모은다"
    program collect "$@" || true
    break
done
echo "=== $(date '+%F %T') 끝, 종료 코드 $CODE (0 끝까지 돎, 1 실패, 3 신호를 받아 멈춤, 4 GPU 메모리가 모자람)"
exit "$CODE"
