import re

PAGE_CHARS = 10000
CONTEXT_BEFORE = 300
CONTEXT_AFTER = 1500
MAX_EXCERPTS = 5


def view_text(text: str, page: int = 1, find: str | None = None) -> str:
    """Return one page of the text or, with `find`, the passages containing that word."""
    if find:
        return find_excerpts(text, find)

    pages = max(1, -(-len(text) // PAGE_CHARS))
    if not 1 <= page <= pages:
        return f"Page {page} does not exist: the text has {pages} page(s)."
    content = text[(page - 1) * PAGE_CHARS : page * PAGE_CHARS]
    if pages == 1:
        return content
    return (
        f"[Page {page} of {pages}. Set page=N to read another page, or find='word' to "
        f"get only the passages containing a word]\n\n{content}"
    )


def find_excerpts(text: str, find: str) -> str:
    matches = [m.start() for m in re.finditer(re.escape(find), text, re.IGNORECASE)]
    if not matches:
        return f"'{find}' does not appear anywhere in the full text ({len(text)} characters)."

    # Matches close to each other end up in the same passage
    spans: list[list[int]] = []
    for position in matches:
        start = max(0, position - CONTEXT_BEFORE)
        end = position + CONTEXT_AFTER
        if spans and start <= spans[-1][1] and end - spans[-1][0] <= PAGE_CHARS:
            spans[-1][1] = end
        else:
            spans.append([start, end])

    shown = [text[start:end] for start, end in spans[:MAX_EXCERPTS]]
    header = (
        f"[{len(matches)} matches for '{find}': "
        f"showing {len(shown)} of {len(spans)} passages]"
    )
    return "\n\n".join(
        [header, *(f"--- Passage {i}\n{s}" for i, s in enumerate(shown, 1))]
    )
