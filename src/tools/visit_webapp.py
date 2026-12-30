import re
from functools import lru_cache
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
from smolagents.tools import Tool

from src.tools.text_view import view_text
from src.tools.wikipedia import USER_AGENT

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
WIKIMEDIA_DOMAINS = ("wikipedia.org", "wikimedia.org", "wikidata.org")


def html_to_markdown(html: str, **options) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = markdownify(str(soup), **options).strip()
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", text)


# Changing page or searching for a word must not download the document again
@lru_cache(maxsize=32)
def fetch_page(url: str) -> str:
    host = urlparse(url).hostname or ""
    # Wikimedia asks programs to identify themselves and throttles those that do not
    is_wikimedia = any(host == d or host.endswith(f".{d}") for d in WIKIMEDIA_DOMAINS)
    user_agent = USER_AGENT if is_wikimedia else BROWSER_USER_AGENT
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=20)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "text/html").lower()
    if "html" in content_type:
        return html_to_markdown(response.text)
    if (
        content_type.startswith("text/")
        or "json" in content_type
        or "xml" in content_type
    ):
        return response.text
    raise ValueError(f"this tool only reads text, but the url contains {content_type}")


class VisitWebpageTool(Tool):
    name = "visit_webpage"
    description = (
        "Visits a webpage at the given url and reads its content as markdown. Long "
        "pages are split into numbered pages: use `find` to jump to the passages "
        "containing a word, instead of slicing the returned text yourself."
    )
    inputs = {
        "url": {"type": "string", "description": "The url of the webpage to visit."},
        "page": {
            "type": "integer",
            "description": "Which page of a long text to read, starting from 1.",
            "nullable": True,
        },
        "find": {
            "type": "string",
            "description": "Return only the passages containing this word or phrase.",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(
        self, url: str, page: int | None = None, find: str | None = None
    ) -> str:
        try:
            return view_text(fetch_page(url), page or 1, find)
        except requests.exceptions.Timeout:
            return "The request timed out. Please try again later or check the URL."
        except (requests.exceptions.RequestException, ValueError) as e:
            return f"Error fetching the webpage: {e}"

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
