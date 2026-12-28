"""정하기 전에 묻는 이해 확인 질문(app/quiz.py)."""
from agents.llm import FakeLLM
from app import quiz as q

LOSS = "원금이 보장되지 않으며, 금리가 오르면 채권 가격이 내려 손실이 발생할 수 있다."


def swap(items):
    items.reverse()


def test_asks_when_money_can_be_lost(product_by_id):
    quiz = q.make_quiz(product_by_id["F-002"], LOSS, FakeLLM([{"when": "금리가 오를 때"}]), shuffle=swap)
    assert quiz.question == "이 상품은 언제 손실이 발생할 수 있나요?" and quiz.options == ["손실이 발생하지 않습니다", "금리가 오를 때", "잘 모르겠습니다"]
    assert (quiz.answer, quiz.lesson) == ("금리가 오를 때", "금리가 오를 때 손실이 발생할 수 있습니다.")
    assert (quiz.source.label, quiz.source.text, quiz.tries) == ("상품 설명", LOSS, 0)


def test_asks_about_the_principal_when_no_moment_is_written(product_by_id):
    llm = FakeLLM([{"when": ""}])
    for loss, calls in ((None, 0), ("투자원금의 손실이 발생할 수 있다.", 1)):   # 손해 문장이 없으면 AI를 부르지 않는다
        quiz = q.make_quiz(product_by_id["F-001"], loss, llm, shuffle=swap)
        assert len(llm.calls) == calls
        assert quiz.question == "이 상품은 원금이 보장되나요?" and quiz.answer == "아니요, 원금을 잃을 수 있습니다"
        assert quiz.options == ["아니요, 원금을 잃을 수 있습니다", "네, 보장됩니다", "잘 모르겠습니다"]
        assert (quiz.source.label, quiz.source.text) == ("상품 정보", "원금 보장 여부: 보장 아님")


def test_the_order_is_shuffled_but_not_knowing_stays_last(product_by_id):
    seen = {tuple(q.make_quiz(product_by_id["F-001"], None, FakeLLM([])).options) for _ in range(50)}
    assert len(seen) == 2 and {options[-1] for options in seen} == {"잘 모르겠습니다"}
