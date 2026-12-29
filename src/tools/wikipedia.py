import re
from datetime import date as Date
from functools import lru_cache
from html import unescape

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
from smolagents.tools import Tool

from src.tools.text_view import view_text

USER_AGENT = "gaia-course-agent/0.1 python-requests"

LANGUAGE_INPUT = {
    "type": "string",
    "description": "Wikipedia language code, 'en' by default.",
    "nullable": True,
}


def call_api(language: str, **params) -> dict:
    if not re.fullmatch(r"[a-z-]{2,12}", language):
        raise ValueError(f"Invalid Wikipedia language code: {language!r}")
    response = requests.get(
        f"https://{language}.wikipedia.org/w/api.php",
        params={"format": "json", "formatversion": 2, **params},
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise ValueError(f"Wikipedia error: {data['error'].get('info')}")
    return data


def strip_html(html: str) -> str:
    return unescape(re.sub(r"<[^>]+>", "", html))


def article_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, sup.reference, .mw-editsection, .navbox"):
        tag.decompose()
    text = markdownify(str(soup), strip=["a", "img"], heading_style="ATX").strip()
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", text)


@lru_cache(maxsize=32)
def find_revision(title: str, date: str | None, language: str) -> tuple[int, str, str]:
    """Restituisce (id, titolo, data) della versione in vigore alla data indicata."""
    params = {"rvstart": f"{Date.fromisoformat(date)}T23:59:59Z"} if date else {}
    data = call_api(
        language,
        action="query",
        prop="revisions",
        titles=title,
        redirects=1,
        rvlimit=1,
        rvprop="ids|timestamp",
        **params,
    )
    page = data["query"]["pages"][0]
    if not page.get("revisions"):
        when = f" on {date}" if date else ""
        raise ValueError(
            f"No Wikipedia article titled {title!r}{when}: use wikipedia_search to "
            "find the exact title"
        )
    revision = page["revisions"][0]
    return revision["revid"], page["title"], revision["timestamp"][:10]


@lru_cache(maxsize=32)
def get_sections(revision_id: int, language: str) -> list[dict]:
    data = call_api(language, action="parse", oldid=revision_id, prop="sections")
    return data["parse"]["sections"]


@lru_cache(maxsize=32)
def get_text(revision_id: int, section: str | None, language: str) -> str:
    params = {"section": section} if section is not None else {}
    data = call_api(language, action="parse", oldid=revision_id, prop="text", **params)
    return article_to_markdown(data["parse"]["text"])


class WikipediaSearchTool(Tool):
    name = "wikipedia_search"
    description = (
        "Searches Wikipedia and returns the titles of the matching articles with a "
        "short snippet. Read an article with wikipedia_page."
    )
    inputs = {
        "query": {"type": "string", "description": "The words to search for."},
        "language": LANGUAGE_INPUT,
    }
    output_type = "string"

    def forward(self, query: str, language: str | None = None) -> str:
        data = call_api(
            language or "en",
            action="query",
            list="search",
            srsearch=query,
            srlimit=8,
        )
        results = data["query"]["search"]
        if not results:
            return "No Wikipedia articles found: try fewer or different words."
        return "\n".join(f"- {r['title']}: {strip_html(r['snippet'])}" for r in results)

    def __init__(self, *args, **kwargs):
        self.is_initialized = False


class WikipediaPageTool(Tool):
    name = "wikipedia_page"
    description = (
        "Reads a Wikipedia article given its title. Without `section` and `find` it "
        "returns the introduction and the list of sections; then call it again with "
        "the `section` you need. It can also read the article as it was on a past date."
    )
    inputs = {
        "title": {"type": "string", "description": "The title of the article."},
        "section": {
            "type": "string",
            "description": "Name of the section to read, subsections included.",
            "nullable": True,
        },
        "find": {
            "type": "string",
            "description": "Return only the passages containing this word or phrase.",
            "nullable": True,
        },
        "date": {
            "type": "string",
            "description": "Read the version of this date (YYYY-MM-DD), e.g. 2022-12-31.",
            "nullable": True,
        },
        "page": {
            "type": "integer",
            "description": "Which page of a long text to read, starting from 1.",
            "nullable": True,
        },
        "language": LANGUAGE_INPUT,
    }
    output_type = "string"

    def forward(
        self,
        title: str,
        section: str | None = None,
        find: str | None = None,
        date: str | None = None,
        page: int | None = None,
        language: str | None = None,
    ) -> str:
        language = language or "en"
        revision_id, title, revision_date = find_revision(title, date, language)
        header = f"# {title} (Wikipedia, version of {revision_date})\n\n"

        if not section and find:
            text = get_text(revision_id, None, language)
            return header + view_text(text, find=find)

        sections = get_sections(revision_id, language)
        names = [strip_html(s["line"]) for s in sections]
        outline = "\n".join(
            f"{'  ' * (int(s['toclevel']) - 1)}- {name}"
            for s, name in zip(sections, names, strict=True)
        )
        if not section:
            intro = get_text(revision_id, "0", language)
            return f"{header}{view_text(intro, page or 1)}\n\n## Sections\n{outline}"

        wanted = section.strip().lower()
        lowered = [name.lower() for name in names]
        index = next((i for i, n in enumerate(lowered) if n == wanted), None)
        if index is None:
            index = next((i for i, n in enumerate(lowered) if wanted in n), None)
        if index is None:
            return f"{header}No section named {section!r}. Sections:\n{outline}"
        text = get_text(revision_id, sections[index]["index"], language)
        return header + view_text(text, page or 1, find)

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
