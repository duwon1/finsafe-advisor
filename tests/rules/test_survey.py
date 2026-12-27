"""투자성향 검사의 점수 계산(rules/survey.py). 점수표와 구간은 하나은행 투자권유기준 원문이다(docs/specs/2026-12-24-risk-survey-design.md)."""
import pytest

from rules.survey import QUESTIONS, SurveyError, judge, risk_type_for

KEYS = [q.key for q in QUESTIONS]


def answers(**chosen):
    """따로 정하지 않은 문항은 안정형으로 굳지 않는 가운데 보기로 답한다."""
    usual = {"age": 2, "assets": 2, "share": 2, "income": 1, "future": 0, "tried": [2], "knows": 1, "purpose": 3, "principal": 1, "loss": 2, "period": 4}
    return [v if isinstance(v, list) else [v] for v in {**usual, **chosen}.values()]


def test_there_are_eleven_questions_worth_forty_two_points():
    assert KEYS == ["age", "assets", "share", "income", "future", "tried", "knows", "purpose", "principal", "loss", "period"]
    assert sum(max(o.score for o in q.options) for q in QUESTIONS) == 42
    assert [q.key for q in QUESTIONS if q.many] == ["tried"]


@pytest.mark.parametrize("key, scores", [
    ("age", [2.5, 2.5, 2.0, 1.5, 1.0, 0.5]), ("assets", [0.5, 0.5, 1.0, 1.0, 1.5]), ("share", [0.5, 0.5, 1.0, 1.5, 2.0]), ("income", [0.5, 1.0, 1.0, 1.5, 2.0]),
    ("future", [3.5, 1.5, 0.5]), ("tried", [1.0, 2.5, 3.5, 4.5, 5.5]), ("knows", [1.0, 2.5, 4.0, 5.5]), ("purpose", [1.0, 2.0, 3.0, 4.0]),
    ("principal", [1.0, 2.0, 3.0]), ("loss", [1.0, 2.0, 4.0, 6.0, 8.5, 10.0]), ("period", [0.5, 1.0, 1.5, 2.0, 2.5])])
def test_the_scores_are_the_ones_in_the_source(key, scores):
    assert [o.score for o in QUESTIONS[KEYS.index(key)].options] == scores


@pytest.mark.parametrize("points, risk_type", [
    (19.5, "안정형"), (20.0, "안정추구형"),        # 47점은 19.74
    (24.5, "안정추구형"), (25.0, "위험중립형"),    # 59점은 24.78
    (30.5, "위험중립형"), (31.0, "적극투자형"),    # 73점은 30.66. 원문의 예: 31점이면 73.81점
    (36.5, "적극투자형"), (37.0, "공격투자형"),    # 87점은 36.54
    (0, "안정형"), (42, "공격투자형")])
def test_each_step_of_the_scale(points, risk_type):
    assert risk_type_for(points) == risk_type


def test_the_answers_add_up():
    # 2.0 + 1.0 + 1.0 + 1.0 + 3.5 + 3.5 + 2.5 + 4.0 + 2.0 + 4.0 + 2.5 = 27
    result = judge(answers())
    assert (result.risk_type, result.why) == ("위험중립형", None)


def test_of_many_products_only_the_riskiest_counts():
    assert judge(answers(tried=[0, 1, 4])) == judge(answers(tried=[4])) != judge(answers(tried=[0]))


BOLD = dict(age=0, assets=4, share=4, income=4, future=0, tried=[4], knows=3, purpose=3, principal=2, loss=5, period=4)


@pytest.mark.parametrize("careful, words", [({"purpose": 1}, "전세금"), ({"principal": 0}, "원금"), ({"loss": 0}, "원금")])
def test_money_that_must_not_be_lost_is_always_the_safest_type(careful, words):
    """다른 답이 아무리 공격적이어도 안정형이다. 점수와 다르게 나온 까닭을 말해 준다."""
    assert judge(answers(**BOLD)).risk_type == "공격투자형"
    result = judge(answers(**{**BOLD, **careful}))
    assert result.risk_type == "안정형" and words in result.why


def test_a_ten_percent_limit_stops_at_the_middle():
    result = judge(answers(**{**BOLD, "loss": 1}))   # 34점이라 점수로는 적극투자형이다
    assert result.risk_type == "위험중립형" and "10%" in result.why
    low = judge(answers(age=5, assets=0, share=0, income=0, future=2, tried=[0], knows=0, purpose=0, loss=1, period=0))
    assert (low.risk_type, low.why) == ("안정형", None)   # 원래 낮으면 올리지 않고, 할 말도 없다


@pytest.mark.parametrize("wrong", [[], [[0]] * 10, [[0]] * 12, answers(age=6), answers(age=-1), answers(age=[0, 1]), answers(age=[]), answers(tried=[]), answers(tried=[0, 0]), answers(tried=[5])])
def test_missing_or_impossible_answers_are_refused(wrong):
    with pytest.raises(SurveyError):
        judge(wrong)
