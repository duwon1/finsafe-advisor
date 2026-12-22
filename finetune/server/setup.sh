#!/usr/bin/env bash
# 학습 환경을 만들고 원본 모델을 받는다. GPU 계산은 하지 않는다. 관리자 권한이 필요 없다.
#
#   bash setup.sh Qwen/Qwen3.5-9B ~/models/Qwen3.5-9B
#
# 환경은 ~/finetune-env에 만든다. 다른 곳에 만들려면 FT_ENV를 정한다(run.sh에도 똑같이).
# 중간에 끊기면 같은 명령을 다시 돌린다. 받은 것은 다시 받지 않는다.
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "쓰는 법: bash setup.sh 모델이름 받을폴더" >&2
    exit 2
fi
MODEL_ID=$1
MODEL_DIR=$2
ENV_DIR=${FT_ENV:-$HOME/finetune-env}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if ! command -v uv >/dev/null; then
    echo "uv가 없다. 먼저 설치한다: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi
command -v tmux >/dev/null || echo "주의: tmux가 없다. run.sh를 쓰려면 있어야 한다"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv \
    || echo "주의: nvidia-smi가 돌지 않는다. GPU가 있는 곳인지 확인한다"
mkdir -p "$MODEL_DIR"
df -h "$ENV_DIR" "$MODEL_DIR" 2>/dev/null || df -h "$HOME"

[ -x "$ENV_DIR/bin/python" ] || uv venv --python 3.12 "$ENV_DIR"
uv pip install --python "$ENV_DIR/bin/python" -r "$HERE/../requirements-train.txt"

UNSLOTH_DISABLE_STATISTICS=1 "$ENV_DIR/bin/python" - <<'PY'
import unsloth  # transformers보다 먼저 불러야 한다
import bitsandbytes, causal_conv1d, fla, peft, torch, transformers
from transformers.models.qwen3_5 import modeling_qwen3_5
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPU 보임:", torch.cuda.is_available())
print("transformers", transformers.__version__, "peft", peft.__version__, "fla", fla.__version__)
PY

"$ENV_DIR/bin/hf" download "$MODEL_ID" --local-dir "$MODEL_DIR"
echo "준비가 끝났다. 다음: bash $HERE/run.sh 자료폴더 $MODEL_DIR 결과폴더 시간"
