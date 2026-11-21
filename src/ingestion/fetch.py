"""Download the starter EUR-Lex corpus as HTML.

Run with ``python -m src.ingestion.fetch``.  The files are deliberately kept
outside source control because EUR-Lex documents are sizeable source material.
"""
from pathlib import Path
import logging
import httpx

RAW_DIR = Path("data/raw")
# DORA is Regulation (EU) 2022/2554.  32024R0889 is a language-related
# regulation and does not contain DORA's ICT-risk articles.
CELEX_IDS = ("32024R1689", "32016R0679", "32022R2554")
URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}"


def fetch_corpus(raw_dir: Path = RAW_DIR) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "RegLens/1.0"}) as client:
        for celex in CELEX_IDS:
            response = client.get(URL.format(celex=celex))
            response.raise_for_status()
            if len(response.content) < 1_000:
                raise RuntimeError(f"EUR-Lex returned an unexpectedly small document for {celex}")
            destination = raw_dir / f"{celex}.html"
            destination.write_bytes(response.content)
            logging.info("Downloaded %s (%d bytes)", destination, len(response.content))
            written.append(destination)
    return written


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fetch_corpus()
