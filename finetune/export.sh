#!/usr/bin/env bash
# 합친 모델을 GGUF로 바꾸고 4비트로 줄여 Ollama에 올린다. 데스크톱의 WSL이나 리눅스 서버에서 돌린다.
#
#   bash finetune/export.sh /mnt/d/models/합친폴더 finsafe-qwen3.5:best
#
# WSL에서는 계산을 윈도우 프로그램이 한다. 변환 환경(transformers 4.57.6)과 Ollama가 윈도우에 있기 때문이다.
# 리눅스에서는(wslpath가 없으면) 리눅스 프로그램을 쓰고, 아래 자리를 모두 환경 변수로 알려 준다.
# llama.cpp는 Ollama 0.40.25가 쓰는 b13494여야 한다. 자리가 다르면 아래 환경 변수로 알려 준다.
#   LLAMA_SRC     변환 코드          /mnt/d/tools/llama-b13494-src
#   LLAMA_BIN     llama-quantize     /mnt/d/tools/llama-b13494
#   LLAMA_PYTHON  변환용 파이썬      /mnt/d/tools/llama-venv/Scripts/python.exe
#   OLLAMA        Ollama 명령        ollama.exe
#   OLLAMA_MODELS Ollama 모델 폴더   윈도우의 OLLAMA_MODELS, 없으면 %USERPROFILE%\.ollama\models
#   WORK_DIR      중간 파일을 둘 곳  합친 폴더의 옆
#   MODELFILE_TEMPLATE  finetune 폴더의 설정 파일  Modelfile.template (Gemma는 Modelfile.gemma)
#   CONVERT_FLAGS  변환에 더 줄 것      --no-mtp (Gemma는 빈 글)
#
# 중간 파일은 다음 단계가 성공하면 지운다. 합친 폴더는 지우지 않는다. 실패하면 같은 명령을 다시 돌린다.
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "쓰는 법: bash export.sh 합친폴더 모델이름" >&2
    exit 2
fi
stop() { echo "멈춘다: $*" >&2; exit 1; }
free_gb() {
    local kb
    kb=$(df --output=avail -k "$1" | tail -n 1) || return 1
    echo $((kb / 1024 / 1024))
}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MERGED=$(cd "$1" && pwd)
NAME=$2
if command -v wslpath >/dev/null; then
    EXE=.exe SEP='\'
    native() { wslpath -w "$1"; }
else
    EXE= SEP=/
    native() { printf '%s\n' "$1"; }
fi
LLAMA_SRC=${LLAMA_SRC:-/mnt/d/tools/llama-b13494-src}
QUANTIZE=${LLAMA_BIN:-/mnt/d/tools/llama-b13494}/llama-quantize$EXE
LLAMA_PYTHON=${LLAMA_PYTHON:-/mnt/d/tools/llama-venv/Scripts/python.exe}
OLLAMA=${OLLAMA:-ollama$EXE}
WORK_DIR=$(cd "${WORK_DIR:-$(dirname "$MERGED")}" && pwd)
MIN_FREE_GB=45
MIN_OLLAMA_GB=10

# 이름이 틀리면 변환을 다 하고 나서야 Ollama가 거절한다. 규칙은 Ollama 0.40.25의 types/model/name.go를 따른다
PART='[A-Za-z0-9_][A-Za-z0-9._-]{0,79}'
[[ $NAME =~ ^$PART(:$PART)?$ ]] || stop "모델 이름은 영문, 숫자, . _ - 로 '이름' 또는 '이름:꼬리표'다: $NAME"
STEM=${NAME/:/-}
BF16=$STEM.bf16.gguf
Q4=$STEM.q4_k_m.gguf
MODELFILE=$STEM.Modelfile
CONVERT_FLAGS=${CONVERT_FLAGS---no-mtp}   # 빈 글로 정하면 주지 않는다. Gemma 4는 이 옵션을 모른다
TEMPLATE_FILE=$HERE/${MODELFILE_TEMPLATE:-Modelfile.template}
[ -f "$TEMPLATE_FILE" ] || stop "모델 설정 파일이 없다: $TEMPLATE_FILE"

# ---- 시작하기 전 확인 ----

[ -f "$MERGED/merge_report.json" ] || stop "merge_report.json이 없다. merge.py가 끝까지 통과한 폴더가 아니다: $MERGED"
[ -f "$LLAMA_SRC/convert_hf_to_gguf.py" ] || stop "변환 코드가 없다: $LLAMA_SRC"
[ -f "$QUANTIZE" ] || stop "llama-quantize가 없다: $QUANTIZE"
[ -f "$LLAMA_PYTHON" ] || stop "변환용 파이썬이 없다: $LLAMA_PYTHON"
MODELS=$("$OLLAMA" list | tr -d '\r') || stop "Ollama가 답하지 않는다. 윈도우에서 켠다"
FULL=$NAME
[[ $FULL == *:* ]] || FULL=$FULL:latest
if awk -v name="$FULL" 'tolower($1) == tolower(name) { found = 1 } END { exit !found }' <<<"$MODELS"; then
    stop "같은 이름의 모델이 이미 있다. 덮어쓰지 않는다: $FULL"
fi
rm -f "$WORK_DIR/$BF16" "$WORK_DIR/$Q4" "$WORK_DIR/$MODELFILE"   # 지난번에 하다 만 것
FREE_GB=$(free_gb "$WORK_DIR") || stop "빈 공간을 알 수 없다: $WORK_DIR"
[ "$FREE_GB" -ge "$MIN_FREE_GB" ] || stop "빈 공간이 ${FREE_GB}GB다. ${MIN_FREE_GB}GB가 필요하다: $WORK_DIR"
if [ -z "${OLLAMA_MODELS:-}" ]; then   # 윈도우의 환경 변수는 WSL에서 안 보여서 윈도우 파이썬에게 묻는다
    OLLAMA_WIN=$("$LLAMA_PYTHON" -X utf8 -c "import os; print(os.environ.get('OLLAMA_MODELS') or os.path.join(os.path.expanduser('~'), '.ollama', 'models'))" | tr -d '\r')
    OLLAMA_MODELS=$(wslpath -u "$OLLAMA_WIN") || OLLAMA_MODELS=$OLLAMA_WIN
fi
OLLAMA_GB=$(free_gb "$OLLAMA_MODELS") || stop "Ollama 모델 폴더를 찾을 수 없다. OLLAMA_MODELS로 알려 준다: $OLLAMA_MODELS"
[ "$OLLAMA_GB" -ge "$MIN_OLLAMA_GB" ] || stop "Ollama 모델 폴더의 빈 공간이 ${OLLAMA_GB}GB다. ${MIN_OLLAMA_GB}GB가 필요하다: $OLLAMA_MODELS"

# wslpath는 아직 없는 파일을 바꾸지 못하는 판이 있어 폴더만 바꾸고 이름을 붙인다
WORK_NATIVE=$(native "$WORK_DIR")$SEP

# ---- 변환 ----

echo "=== $(date '+%F %T') 1/3 GGUF로 바꾼다"
"$LLAMA_PYTHON" -X utf8 "$(native "$LLAMA_SRC")${SEP}convert_hf_to_gguf.py" "$(native "$MERGED")" \
    $CONVERT_FLAGS --outtype bf16 --outfile "$WORK_NATIVE$BF16"
[ -s "$WORK_DIR/$BF16" ] || stop "변환 결과가 없다: $WORK_DIR/$BF16"

echo "=== $(date '+%F %T') 2/3 4비트로 줄인다"
"$QUANTIZE" "$WORK_NATIVE$BF16" "$WORK_NATIVE$Q4" Q4_K_M
[ -s "$WORK_DIR/$Q4" ] || stop "4비트 결과가 없다: $WORK_DIR/$Q4"
rm "$WORK_DIR/$BF16"

echo "=== $(date '+%F %T') 3/3 Ollama에 올린다"
tr -d '\r' <"$TEMPLATE_FILE" | sed "s|__GGUF__|./$Q4|" >"$WORK_DIR/$MODELFILE"
"$OLLAMA" create "$NAME" -f "$WORK_NATIVE$MODELFILE"

# 설정이 하나라도 빠지면 학습 전후를 비교할 수 없다
SHOWN=$("$OLLAMA" show --modelfile "$NAME" | tr -d '\r')
while read -r LINE; do
    grep -qxF -- "$LINE" <<<"$SHOWN" || stop "올린 모델에 설정이 없다: $LINE (다시 하려면 먼저 ollama rm $NAME)"
done < <(tr -d '\r' <"$TEMPLATE_FILE" | grep -E '^(TEMPLATE|RENDERER|PARSER|PARAMETER) ')
rm "$WORK_DIR/$Q4" "$WORK_DIR/$MODELFILE"
echo "=== $(date '+%F %T') 끝났다: $NAME"
echo "합친 폴더는 남아 있다. 더 쓰지 않으면 지운다: $MERGED"
