"""Split EUR-Lex HTML into citable articles, never arbitrary text windows."""
from __future__ import annotations
from pathlib import Path
import re
from bs4 import BeautifulSoup

ARTICLE = re.compile(r"^\s*Article\s+(\d+[A-Za-z]?)\s*$", re.I)


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def chunk_html(html: str, celex: str) -> list[dict]:
    """Return one complete, uniquely citable chunk for each numbered article."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    # EUR-Lex variations use DIV, P, or headings for article labels.  Walking
    # document order makes this resilient to each regulation's export layout.
    nodes = soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "li"])
    articles: list[dict] = []
    current_number: str | None = None
    current_parts: list[str] = []
    seen: set[str] = set()

    def flush() -> None:
        nonlocal current_number, current_parts
        if not current_number:
            return
        text = _normalise(" ".join(current_parts))
        # Article declaration and at least some content are required.  Some
        # EUR-Lex navigation labels repeat headings; retain only the body copy.
        if len(text) > len(f"Article {current_number}") and current_number not in seen:
            seen.add(current_number)
            articles.append({
                "celex": celex,
                "article": current_number,
                "text": text,
                "title": f"Article {current_number}",
            })
        current_number, current_parts = None, []

    for node in nodes:
        # Avoid reading a parent and all of its textual children twice.
        if node.find(["p", "div", "h1", "h2", "h3", "h4", "li"]):
            continue
        value = _normalise(node.get_text(" ", strip=True))
        if not value:
            continue
        match = ARTICLE.match(value)
        if match:
            flush()
            current_number = match.group(1)
            current_parts = [f"Article {current_number}"]
        elif current_number:
            current_parts.append(value)
    flush()
    return articles


def chunk_file(path: str | Path) -> list[dict]:
    source = Path(path)
    return chunk_html(source.read_text(encoding="utf-8", errors="replace"), source.stem)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Print article chunking summary for EUR-Lex HTML")
    parser.add_argument("html_file")
    args = parser.parse_args()
    chunks = chunk_file(args.html_file)
    print(f"Parsed {len(chunks)} articles")
    if chunks:
        print(f"[{chunks[0]['celex']} Art. {chunks[0]['article']}] {chunks[0]['text'][:500]}")
