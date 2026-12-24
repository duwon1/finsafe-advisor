#!/usr/bin/env bash
# auto.py가 따로 떼어 켜는 긴 일 하나: 변환이나 채점. 끊기면 같은 명령이 이어 한다. Ollama는 auto.py가 먼저 켜 둔다.
#
#   bash work.sh convert 모델이름 LoRA폴더      합치고 4비트로 줄여(양자화) Ollama에 올린다. GPU는 쓰지 않는다
#   bash work.sh dev|compare 모델이름 글자수    개발용 200문제나 비교용 286문제를 채점한다. 문항마다 저장된다
#
# FINSAFE와 FT_ENV가 정해져 있어야 한다(서버의 activate.sh).
# 끝까지 잘 되었을 때만 결과 파일이 생긴다: logs/auto/convert_모델.json, logs/score_dev_모델.json
set -euo pipefail

KIND=$1 MODEL=$2
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$FINSAFE"
export OLLAMA_HOST=127.0.0.1:11434 PYTHONUTF8=1

if [ "$KIND" = convert ]; then
    ADAPTER=$3 MERGED=merge/$MODEL
    export OLLAMA=$FINSAFE/ollama/bin/ollama OLLAMA_MODELS=$FINSAFE/models/ollama
    export LLAMA_SRC=$FINSAFE/llama/src LLAMA_BIN=$FINSAFE/llama/bin LLAMA_PYTHON=$FT_ENV/bin/python
    export LD_LIBRARY_PATH=$FINSAFE/llama/bin CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16
    export FT_FAMILY=gemma MODELFILE_TEMPLATE=Modelfile.gemma CONVERT_FLAGS=""
    "$OLLAMA" list >/dev/null   # 꺼져 있으면 오래 합치기 전에 여기서 멈춘다
    uploaded() { local models; models=$("$OLLAMA" list); grep -q "^$MODEL:latest" <<<"$models"; }
    # 합친 폴더는 export.sh가 올린 모델의 설정까지 확인한 뒤에 지운다. 남아 있으면 확인하지 못한 모델이라 다시 올린다
    if uploaded && [ -e "$MERGED" ]; then
        "$OLLAMA" rm "$MODEL"
    fi
    if ! uploaded; then
        if [ ! -f "$MERGED/merge_report.json" ]; then   # 합치다 끊겼으면 처음부터 합친다
            rm -rf "$MERGED"
            nice -n 15 "$FT_ENV/bin/python" "$CODE/finetune/merge.py" --base models/gemma-4-12B-it --adapter "$ADAPTER" \
                --base-sha256 "$CODE/finetune/base-gemma-12b.sha256" --out "$MERGED"
        fi
        nice -n 15 bash "$CODE/finetune/export.sh" "$MERGED" "$MODEL"
        rm "$MERGED/merge_report.json"   # 지우다 끊긴 폴더를 온전한 것으로 보지 않게 이것부터 지운다
        rm -r "$MERGED"
    fi
    echo '{}' > "logs/auto/convert_$MODEL.json"
    exit
fi

LIMIT=$3 RESULT=$FINSAFE/logs/score_${KIND}_$MODEL.json
export AIHUB_DATA_DIR=$FINSAFE/data/aihub EXAM_DIR=$FINSAFE/data/exam
mkdir -p data/gemma1
cd "$CODE"
"$FINSAFE/env-gen/bin/python" -m finetune.pick score --items "$FINSAFE/data/pick-$LIMIT/$KIND.items.jsonl" \
    --rows "$FINSAFE/data/gemma1/$KIND.$MODEL.jsonl" --model "$MODEL" --limit "$LIMIT" --workers 2 \
    >"$RESULT.tmp" 2>"$RESULT.err"
mv "$RESULT.tmp" "$RESULT"
