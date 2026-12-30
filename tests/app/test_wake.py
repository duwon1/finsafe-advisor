"""상담 화면을 열 때 쉬던 AI를 미리 깨우기."""
import pytest

pytest.importorskip("fastapi")

from ollama import ResponseError  # noqa: E402

from agents.llm import FakeLLM, OllamaLLM  # noqa: E402
from test_web import open_client  # noqa: E402, F401


class Sleeper(FakeLLM):
    def __init__(self, broken=False):
        super().__init__([])
        self.woken, self.broken = 0, broken

    def wake(self):
        self.woken += 1
        if self.broken:
            raise ConnectionError("꺼져 있음")


def test_opening_the_talk_wakes_the_model(open_client):
    ai = Sleeper()
    got = open_client(lambda: (ai, ai, ai, ai), who="A").post("/api/chat/wake", json={})
    assert got.status_code == 200 and got.json() == {"awake": True} and ai.woken == 1


def test_a_stranger_cannot_wake_it(open_client):
    """켜질 때마다 무료 시간이 준다."""
    ai = Sleeper()
    assert open_client(lambda: (ai, ai, ai, ai)).post("/api/chat/wake", json={}).status_code == 401 and not ai.woken


def test_a_model_that_does_not_wake_leaves_the_talk_usable(open_client):
    ai = Sleeper(broken=True)
    client = open_client(lambda: (ai, ai, ai, ai), who="A")
    got = client.post("/api/chat/wake", json={})
    assert got.status_code == 200 and got.json() == {"awake": False}
    assert client.get("/api/chat").status_code == 200


def test_waking_asks_only_what_is_loaded():
    """글을 만들게 하지 않는다. 대답이 오면 켜진 것이다."""
    asked = []

    class Client:
        def ps(self):
            asked.append("ps")
    OllamaLLM(client=Client()).wake()
    assert asked == ["ps"]


def test_only_a_real_answer_counts_as_awake():
    """없는 주소라는 답(404)도 켜진 것이 아니다. 주소가 틀렸는데 켜졌다고 믿으면, 고객은 말한 뒤에야 안 된다는 것을 안다."""
    class Client:
        def ps(self):
            raise ResponseError("Not Found", 404)
    with pytest.raises(ResponseError):
        OllamaLLM(client=Client()).wake()
