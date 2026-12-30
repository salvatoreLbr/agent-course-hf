"""Tests of web search, page reading and Wikipedia, without network."""

from types import SimpleNamespace

import pytest

from src.tools import visit_webapp, web_search, wikipedia
from src.tools.text_view import PAGE_CHARS, view_text


def test_pages_cover_the_whole_text():
    text = "".join(f"{i:06d}" for i in range(4000))
    pages = [view_text(text, n).split("]\n\n", 1)[1] for n in (1, 2, 3)]
    assert "".join(pages) == text
    assert "does not exist" in view_text(text, 4)
    assert view_text("short") == "short"


def test_find_reaches_the_middle_of_a_long_text():
    text = "x" * 30000 + " Studio Albums: Corazón Libre " + "y" * 30000
    result = view_text(text, find="studio albums")
    assert "Corazón Libre" in result
    assert len(result) < PAGE_CHARS
    assert "does not appear" in view_text(text, find="missing")


def fake_response(html):
    return SimpleNamespace(
        text=html,
        headers={"Content-Type": "text/html"},
        raise_for_status=lambda: None,
    )


def test_page_is_downloaded_once_and_wikimedia_gets_honest_agent(monkeypatch):
    calls = []

    def get(url, headers, timeout):
        calls.append(headers["User-Agent"])
        return fake_response("<script>bad()</script><p>hello</p>")

    monkeypatch.setattr(visit_webapp.requests, "get", get)
    visit_webapp.fetch_page.cache_clear()
    tool = visit_webapp.VisitWebpageTool()
    url = "https://en.wikipedia.org/wiki/X"
    assert tool.forward(url) == "hello"
    assert "1 matches" in tool.forward(url, find="hello")
    assert calls == [wikipedia.USER_AGENT]
    tool.forward("https://notwikipedia.org/")
    assert calls[1] == visit_webapp.BROWSER_USER_AGENT


GOOD = {"title": "good", "url": "https://a.b", "content": "text"}


@pytest.fixture
def engines(monkeypatch):
    """Fake Tavily and ddgs: `tavily` and `ddgs` are the results, `headers` the request."""
    state = SimpleNamespace(tavily=[], ddgs=[], headers=None)

    def post(url, headers, json, timeout):
        state.headers = headers
        return SimpleNamespace(
            json=lambda: {"results": state.tavily}, raise_for_status=lambda: None
        )

    fake_ddgs = SimpleNamespace(text=lambda query, max_results: state.ddgs)
    monkeypatch.setattr(web_search.requests, "post", post)
    monkeypatch.setattr(web_search, "DDGS", lambda: fake_ddgs)
    return state


@pytest.mark.parametrize(
    "key, header",
    [
        ("k", {"Authorization": "Bearer k"}),
        ("", {"X-Tavily-Access-Mode": "keyless"}),
    ],
)
def test_search_uses_tavily_with_or_without_key(monkeypatch, engines, key, header):
    monkeypatch.setenv("TAVILY_API_KEY", key)
    engines.tavily = [GOOD]
    assert "[good](https://a.b)\ntext" in web_search.WebSearchTool().forward("q")
    assert engines.headers == header


def test_search_falls_back_to_ddgs_and_drops_broken_links(engines):
    engines.ddgs = [
        {"title": "bad", "href": "/go/v1/x", "body": ""},
        {"title": "good", "href": "https://a.b", "body": "text"},
    ]
    result = web_search.WebSearchTool().forward("q")
    assert "good" in result
    assert "bad" not in result


def test_search_failure_suggests_other_tools(engines):
    with pytest.raises(RuntimeError, match="wikipedia_search"):
        web_search.WebSearchTool().forward("q")


def test_wikipedia_section_of_a_past_version(monkeypatch):
    requests = []

    def call_api(language, **params):
        requests.append(params)
        if params["action"] == "query":
            revision = {"revid": 7, "timestamp": "2022-12-09T00:00:00Z"}
            return {"query": {"pages": [{"title": "X", "revisions": [revision]}]}}
        if params["prop"] == "sections":
            names = ["Life", "Discography", "<i>Studio</i> albums"]
            sections = [
                {"line": n, "toclevel": 1, "index": str(i)}
                for i, n in enumerate(names, 1)
            ]
            return {"parse": {"sections": sections}}
        return {"parse": {"text": f"<p>section {params.get('section')}</p>"}}

    monkeypatch.setattr(wikipedia, "call_api", call_api)
    for cached in (wikipedia.find_revision, wikipedia.get_sections, wikipedia.get_text):
        cached.cache_clear()
    tool = wikipedia.WikipediaPageTool()
    result = tool.forward("x", section="studio albums", date="2022-12-31")
    assert "section 3" in result
    assert "2022-12-09" in result
    assert requests[0]["rvstart"] == "2022-12-31T23:59:59Z"
    assert "- Studio albums" in tool.forward("x", date="2022-12-31")
    assert "No section named" in tool.forward("x", section="Awards", date="2022-12-31")
    for cached in (wikipedia.find_revision, wikipedia.get_sections, wikipedia.get_text):
        cached.cache_clear()
