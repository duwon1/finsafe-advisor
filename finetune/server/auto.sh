#!/usr/bin/env bash
# 학습, 변환, 채점, 다음 학습을 잇는다: 1분마다 auto.py의 tick을 부른다. 모두 끝나거나 밤이 되면(21:40) 스스로 멈춘다.
#
#   bash auto.sh     켜고, 지금 상태를 한 줄로 알린 뒤 바로 돌아온다. 여러 번 불러도 하나만 돈다
#
# 기록은 logs/auto에 있다: RUNS.md(사람이 읽는 표), events.jsonl(일어난 일), loop.log(상태가 바뀐 때)
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${FINSAFE_DIR:-$HOME/work/finsafe}/activate.sh"
cd "$FINSAFE" || exit 1
export PYTHONUTF8=1
auto() { "$FT_ENV/bin/python" "$HERE/../auto.py" "$1"; }

if [ "${1:-}" != --loop ]; then
    mkdir -p logs/auto
    # -o: 잠금을 flock만 쥔다. 여기서 켜는 학습이 물려받으면 루프가 죽어도 잠금이 풀리지 않는다
    setsid nohup flock -n -o logs/auto_loop.lock bash "$HERE/auto.sh" --loop >>logs/auto/loop.log 2>&1 </dev/null &
    auto report | sed -n 1p
    exit
fi

LAST=
while :; do
    CODE=0
    LINE=$(auto tick 2>&1) || CODE=$?
    [ "$LINE" = "$LAST" ] || echo "$(TZ=KST-9 date '+%F %T') $LINE"
    LAST=$LINE
    [ "$CODE" -ne 10 ] || exit 0
    sleep "${TICK_SECONDS:-60}"
done
