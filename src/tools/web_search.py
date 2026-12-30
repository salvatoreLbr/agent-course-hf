import logging
import os

import requests
from ddgs import DDGS
from smolagents.tools import Tool

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
# Every result stays in the model's context until the question is finished
MAX_EXTRACT_CHARS = 700


def format_results(results: list[tuple[str, str, str]]) -> str:
    # Some engines return relative links, which are unusable
    valid = [r for r in results if r[1].startswith("http")]
    if not valid:
        raise RuntimeError("no results with a valid link")
    return "\n\n".join(
        f"[{title}]({url})\n{text[:MAX_EXTRACT_CHARS]}" for title, url, text in valid
    )


def search_tavily(query: str, max_results: int) -> str:
    key = os.getenv("TAVILY_API_KEY")
    # Tavily also works without a key, but with a lower rate limit
    headers = (
        {"Authorization": f"Bearer {key}"}
        if key
        else {"X-Tavily-Access-Mode": "keyless"}
    )
    response = requests.post(
        TAVILY_URL,
        headers=headers,
        json={"query": query, "max_results": max_results, "search_depth": "basic"},
        timeout=30,
    )
    response.raise_for_status()
    results = response.json()["results"]
    return format_results([(r["title"], r["url"], r["content"]) for r in results])


def search_ddgs(query: str, max_results: int) -> str:
    results = DDGS().text(query, max_results=max_results)
    return format_results([(r["title"], r["href"], r["body"]) for r in results])


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Searches the web and returns the most relevant results with their links and "
        "a short extract of each page: open the page with visit_webpage to read more. For encyclopedic facts prefer wikipedia_search."
    )
    inputs = {
        "query": {"type": "string", "description": "The search query to perform."}
    }
    output_type = "string"

    def __init__(self, max_results: int = 6):
        super().__init__()
        self.max_results = max_results

    def forward(self, query: str) -> str:
        errors = []
        for name, search in (("Tavily", search_tavily), ("ddgs", search_ddgs)):
            try:
                return "## Search Results\n\n" + search(query, self.max_results)
            except Exception as e:
                logger.warning("Web search with %s failed: %s", name, e)
                errors.append(f"{name}: {e}")

        raise RuntimeError(
            f"Web search is not available now ({'; '.join(errors)}). Do not repeat it "
            "with similar words: use wikipedia_search or visit_webpage instead."
        )
