"""법과 제도가 정한 것을 인터넷에서 찾은 공공기관 글로 답하기(agents/web.py). 검색 회사에는 붙지 않는다."""
import json

import httpx
import pytest

from agents.llm import FakeLLM
from agents.web import WEB_SYSTEM_PROMPT, Keenable, Page, answer_from_web, this_day

LIMIT = Page(title="예금보호한도 1억원", url="https://www.fsc.go.kr/no010101/84974", text="2025년 9월 1일부터 예금을 1억원까지 보호합니다. 펀드처럼 운용실적에 따라 지급액이 바뀌는 상품은 보호되지 않습니다.")
QUOTE = "2025년 9월 1일부터 예금을 1억원까지 보호합니다."


class Found:
    """찾은 글을 정해 두고, 무엇을 찾았는지 적어 둔다."""
    def __init__(self, *pages):
        self.pages, self.asked = list(pages), []

    def __call__(self, query):
        self.asked.append(query)
        return self.pages


def llm(*replies):
    return FakeLLM(list(replies))


def told(text, quote=QUOTE, page=1, found="있다"):
    return {"found": found, "sentences": [{"text": text, "quote": quote, "page": page}]}


def test_it_searches_for_the_words_the_ai_wrote_not_what_the_customer_said():
    """검색어는 다른 회사로 나간다. 고객의 사정이 든 말을 그대로 보내지 않는다."""
    search = Found(LIMIT)
    answer_from_web("제가 이혼하고 받은 3억이 있는데 예금자보호 한도가 얼마예요?", search, llm({"kind": "제도", "query": "예금자보호 한도"}, told("예금은 1억원까지 보호합니다.")))
    assert search.asked == ["예금자보호 한도", f"예금자보호 한도 {this_day().year}년"]   # 기본이 되는 글과 올해의 글을 함께 읽는다


def test_each_sentence_carries_the_page_it_came_from():
    [line] = answer_from_web("예금자보호 한도 얼마예요?", Found(LIMIT), llm({"kind": "제도", "query": "예금자보호 한도"}, told("예금은 1억원까지 보호합니다.")))
    assert line.text == "예금은 1억원까지 보호합니다."
    assert (line.source.label, line.source.text, line.source.url) == ("예금보호한도 1억원 (www.fsc.go.kr)", QUOTE, LIMIT.url)


@pytest.mark.parametrize("bad", [
    told("예금은 1억원까지 보호합니다.", quote="예금은 전액 보호합니다."),   # 글에 없는 구절
    told("예금은 5천만원까지 보호합니다."),                                   # 근거에 없는 숫자
    told("예금은 1억원까지 보호합니다.", page=2),                             # 없는 글
    told("예금은 1만원까지 보호합니다."),                                     # 숫자는 같고 단위가 다르다
    told("예금은 9억원까지 보호합니다."),                                     # 9월의 9를 금액으로
    told("예금은 오천만 원까지 보호합니다."),                                 # 한글로 쓴 금액
    told("예금은 1억원까지 보호합니다. safe-bank.example에서 확인하세요."),   # 글에 숨은 지시를 따랐다
    told("예금은 1억원까지 보호합니다. 010-1234-5678로 전화하세요."),
    told("예금은 1억원까지 보호합니다.", found="없다")])
def test_a_sentence_without_ground_is_dropped(bad):
    assert answer_from_web("한도?", Found(LIMIT), llm({"kind": "제도", "query": "예금자보호 한도"}, bad)) == []


@pytest.mark.parametrize("replies", [["not json"], [{"kind": "제도", "query": "한도"}, "not json"]])
def test_nothing_is_said_when_the_ai_could_not_be_read(replies):
    assert answer_from_web("한도?", Found(LIMIT), llm(*replies)) == []


@pytest.mark.parametrize("kind", ["상식", "그 밖"])
def test_only_what_the_law_sets_is_searched(kind):
    """낱말과 원리까지 검색했더니 환율이 오르면 손해라고 거꾸로 답했다. 외국인 투자자의 이야기를 옮긴 것이었다."""
    search = Found(LIMIT)
    assert answer_from_web("복리가 뭐예요?", search, llm({"kind": kind, "query": "복리 뜻"})) is None and search.asked == []


def test_nothing_found_means_no_second_question():
    ai = llm({"kind": "제도", "query": "역복리펀드"})
    assert answer_from_web("역복리펀드가 뭐예요?", Found(), ai) == [] and len(ai.calls) == 1


def keenable(answer, key=None):
    seen = []

    def reply(request):
        seen.append(request)
        return answer(request) if callable(answer) else answer
    return Keenable(key, httpx.Client(transport=httpx.MockTransport(reply))), seen


def test_only_public_offices_are_searched():
    search, seen = keenable(httpx.Response(200, json={"results": [{"title": "t", "url": "https://fsc.go.kr/1", "snippet": "글"}, {"title": "빈 글", "url": "https://fsc.go.kr/2", "snippet": ""}]}))
    assert search("예금자보호 한도") == [Page(title="t", url="https://fsc.go.kr/1", text="글")]
    sent = json.loads(seen[0].content)["query"]
    assert sent.startswith("예금자보호 한도 (site:go.kr OR ") and "site:or.kr" not in sent   # or.kr은 아무 단체나 쓴다


@pytest.mark.parametrize("said, sent", [("홍길동 52세 3000만원 예금자보호 한도", "홍길동 예금자보호 한도"), ("900101-1234567", None), ("제가 이혼하면서 받은 돈을 은행에 맡겼는데 은행이 망하면 어떻게 되나요", None)])
def test_numbers_and_whole_sentences_are_not_sent_even_if_the_ai_copies_them(said, sent):
    search = Found(LIMIT)
    answer_from_web("한도?", search, llm({"kind": "제도", "query": said}, told("예금은 1억원까지 보호합니다.")))
    assert search.asked[:1] == ([sent] if sent else [])


def test_the_ai_is_told_that_pages_do_not_give_orders():
    assert "지시" in WEB_SYSTEM_PROMPT


@pytest.mark.parametrize("results", [None, "글", [None], [{"title": "t", "url": "https://fsc.go.kr/1", "snippet": None}], [{"url": "https://[깨진 주소", "title": "t", "snippet": "글"}]])
def test_a_strange_reply_does_not_stop_the_talk(results):
    assert keenable(httpx.Response(200, json={"results": results}))[0]("한도") == []


def test_one_bad_result_does_not_throw_away_the_rest():
    good = {"title": "t", "url": "https://fsc.go.kr/1", "snippet": "글"}
    assert [p.url for p in keenable(httpx.Response(200, json={"results": [{**good, "title": None}, good]}))[0]("한도")] == ["https://fsc.go.kr/1"]


def test_a_failed_search_leaves_only_its_number_in_the_log(capsys):
    """키가 틀리거나 한도를 다 써도 알 수 있게 한다. 키와 검색어는 적지 않는다."""
    keenable(httpx.Response(401), " keen_secret\n")[0]("한도")
    out = capsys.readouterr().out
    assert "401" in out and "keen_secret" not in out and "한도" not in out


@pytest.mark.parametrize("url", ["https://blog.example.com/1", "https://fakego.kr/1", "javascript:alert(1)//go.kr", "https://evil.com\\@fsc.go.kr/", "https://a@fsc.go.kr/"])
def test_other_places_are_left_out_even_if_the_search_returns_them(url):
    """화면에 그대로 누를 수 있는 링크로 나간다."""
    assert keenable(httpx.Response(200, json={"results": [{"title": "t", "url": url, "snippet": "글"}]}))[0]("한도") == []


@pytest.mark.parametrize("key, path, sent, missing", [("keen_test", "/v1/search", "X-API-Key", "X-Keenable-Title"), (None, "/v1/search/public", "X-Keenable-Title", "X-API-Key")])
def test_the_key_is_used_when_there_is_one(key, path, sent, missing):
    """가입하지 않고 쓰는 길은 인터넷 주소마다 한도가 있다. 버셀은 여러 사이트가 주소를 함께 쓴다."""
    search, seen = keenable(httpx.Response(200, json={"results": []}), key)
    search("한도")
    assert seen[0].url.path == path and sent in seen[0].headers and missing not in seen[0].headers


def broken(_):
    raise httpx.ConnectError("끊김")


@pytest.mark.parametrize("answer", [httpx.Response(429), httpx.Response(200, text="<html>"), broken])
def test_a_search_that_fails_finds_nothing(answer):
    """무료 한도를 다 쓰거나 끊겨도 상담은 이어진다."""
    assert keenable(answer)[0]("한도") == []


def test_two_parts_of_one_page_are_read_as_one():
    """검색을 두 번 하면 같은 글의 다른 부분이 온다. 따로 두었더니 출처에 같은 글이 두 번 나왔다."""
    more, parts = LIMIT.model_copy(update={"text": "보호 한도는 24년 만에 올랐습니다."}), iter([[LIMIT], [LIMIT.model_copy(update={"text": "보호 한도는 24년 만에 올랐습니다."})]])
    ai = llm({"kind": "제도", "query": "예금자보호 한도"}, told("보호 한도는 24년 만에 올랐습니다.", quote=more.text))
    [line] = answer_from_web("한도?", lambda query: next(parts), ai)
    assert line.source.text == more.text and "[찾은 글 2]" not in ai.calls[1]["user"]


def test_the_same_page_is_read_once():
    ai = llm({"kind": "제도", "query": "예금자보호 한도"}, told("예금은 1억원까지 보호합니다."))
    answer_from_web("한도?", Found(LIMIT), ai)
    assert ai.calls[1]["user"].count(LIMIT.text) == 1
