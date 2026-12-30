"""LLM 호출 인터페이스. 테스트는 FakeLLM, 실제 실행은 OllamaLLM."""
import os
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gemma4:12b"   # 학습하지 않은 Gemma. 상품 고르기만 학습한 모델(RECOMMEND_MODEL)이 한다
NUM_CTX = 16384   # Ollama 기본 4096은 상품 10개 프롬프트를 자른다
NUM_PREDICT = 4096   # 같은 말을 되풀이하는 답이 밤새 도는 채점을 멈추지 않게 한다


class LLMOutputError(Exception):
    """LLM 답이 JSON이 아니거나 형식이 맞지 않다."""


class LLM(Protocol):
    def chat_json(self, system: str, user: str, schema: type[T]) -> T: ...

    def wake(self) -> None: ...


class FakeLLM:
    """미리 정한 응답을 순서대로 schema로 검증해 돌려준다."""

    def __init__(self, responses: list[BaseModel | dict | str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat_json(self, system: str, user: str, schema: type[T]) -> T:
        self.calls.append({"system": system, "user": user, "schema": schema})
        assert self.responses, "FakeLLM 응답이 바닥났습니다"
        response = self.responses.pop(0)
        try:
            if isinstance(response, str):
                return schema.model_validate_json(response)
            if isinstance(response, dict):
                return schema.model_validate(response)
            return schema.model_validate(response.model_dump())
        except ValidationError as e:
            raise LLMOutputError(str(e)) from e

    def wake(self) -> None:
        pass


class OllamaLLM:
    def __init__(self, model: str | None = None, host: str | None = None,
                 temperature: float = 0.0, client=None):
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL
        self.temperature = temperature
        if client is None:
            import ollama
            client = ollama.Client(host=host)
        self.client = client
        self.last_tokens: int | None = None   # 마지막 호출의 입력+출력 토큰 수

    def chat_json(self, system: str, user: str, schema: type[T]) -> T:
        error: ValidationError | None = None
        for _ in range(2):
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                format=schema.model_json_schema(),
                think=False,
                options={"temperature": self.temperature, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
            )
            prompt_tokens = getattr(response, "prompt_eval_count", None)
            output_tokens = getattr(response, "eval_count", None)
            self.last_tokens = (None if prompt_tokens is None or output_tokens is None
                                else prompt_tokens + output_tokens)
            try:
                return schema.model_validate_json(response.message.content)
            except ValidationError as e:
                error = e
        raise LLMOutputError(str(error)) from error

    def wake(self) -> None:
        """쉬던 AI 서버를 켠다. 대답이 오면 켜진 것이다. 글을 만들게 하지는 않는다."""
        self.client.ps()
