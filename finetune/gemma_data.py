"""Qwen용으로 만든 학습 자료의 글 틀만 Gemma 4의 것으로 바꾼다: python -m finetune.gemma_data 원래폴더 새폴더

지시문, 질문, 상품 설명, 답은 한 글자도 바꾸지 않는다. 화면에는 개수만 찍는다.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

QWEN = re.compile(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*)<\|im_end\|>\n"
                  r"<\|im_start\|>assistant\n<think>\n\n</think>\n\n", re.S)
MARKS = re.compile(r"<\|?(turn|channel|im_start|im_end)\|?>")


def to_gemma(prompt: str) -> str:
    """Ollama가 생각 모드를 끄고 gemma4에 보내는 글. 맨 뒤의 빈 thought는 생각을 끝냈다는 표시다."""
    found = QWEN.fullmatch(prompt)
    if not found or any(MARKS.search(part) for part in found.groups()):
        raise ValueError("Qwen용 글의 모양이 아니다")
    system, user = found.groups()
    return (f"<bos><|turn>system\n{system}<turn|>\n<|turn>user\n{user}<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>")


def main(source: Path, out: Path) -> None:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)   # 있던 자료 위에 쓰지 않는다
    for name, known in manifest["files"].items():
        body = (source / name).read_bytes()
        if hashlib.sha256(body).hexdigest() != known["sha256"]:
            raise ValueError(f"{name}의 해시가 manifest.json과 다르다")
        rows = [json.loads(line) for line in body.decode("utf-8").split("\n") if line]
        text = "".join(json.dumps({**row, "prompt": to_gemma(row["prompt"])}, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        (out / name).write_bytes(text)
        manifest["files"][name] = {**known, "sha256": hashlib.sha256(text).hexdigest()}
        print(name, len(rows), "문항")
    manifest["frame"] = "gemma4"
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
