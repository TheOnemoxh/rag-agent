"""Download the official pages listed in ``sources.yaml`` and build the snapshot."""

from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
import yaml

from laboral.config import local_today
from laboral.corpus.parser import parse_html
from laboral.corpus.schema import CorpusDocument, SourceSpec

SOURCES_FILE = Path(__file__).with_name("sources.yaml")
MAX_PAGES = 80
_CST_AMENDMENT = re.compile(
    r"^(Modif[ií]quese|Adici[oó]nese|Se adiciona|Sustit[uú]yase|Der[oó]guese)\b[^\n]{0,200}?"
    r"C[oó]digo Sustantivo del Trabajo",
    re.IGNORECASE,
)
USER_AGENT = "laboral-co-corpus/0.1 (+portfolio project; polite, cached downloads)"
# Only the Senate's official compilation is a trusted source of law text.
OFFICIAL_HOSTS = frozenset({"www.secretariasenado.gov.co"})
PAUSE_SECONDS = 1.0  # between pages of the same law, to go easy on the server
RETRIES = 3


def load_sources(path: Path = SOURCES_FILE) -> list[SourceSpec]:
    specs = [SourceSpec.model_validate(item) for item in yaml.safe_load(path.read_text("utf-8"))]
    for spec in specs:
        url = urlsplit(spec.url)
        # The Senate's https port does not answer from GitHub's runners (connection timeouts
        # on 2026-12-23), so http is accepted for its host; every refresh is reviewed in a
        # pull request before the demo uses it, and citations link to the https pages.
        if url.scheme not in ("http", "https") or url.hostname not in OFFICIAL_HOSTS:
            raise ValueError(f"{spec.code}: sources must be URLs on {sorted(OFFICIAL_HOSTS)}")
    return specs


def _get(client: httpx.Client, url: str, host: str | None) -> httpx.Response:
    """GET with a few retries on network errors and 5xx, refusing redirects off the host."""
    for attempt in range(RETRIES):
        try:
            response = client.get(url)
            if response.status_code < 500 or attempt == RETRIES - 1:
                break
        except httpx.TransportError:
            if attempt == RETRIES - 1:
                raise
        time.sleep(PAUSE_SECONDS * 2**attempt)
    response.raise_for_status()
    if response.url.host != host:
        raise httpx.HTTPError(f"{url} redirected to another host: {response.url.host}")
    return response


def page_links(index_html: str, index_url: str) -> list[str]:
    """Continuation pages of a long code: ``codigo_x_pr001.html``, ``_pr002`` ..."""
    stem = index_url.rsplit("/", 1)[-1].removesuffix(".html")
    pattern = re.compile(rf'href="([^"]*{re.escape(stem)}_pr\d+\.html)"', re.IGNORECASE)
    links = {urljoin(index_url, match) for match in pattern.findall(index_html)}
    return sorted(links)


def _decode(response: httpx.Response) -> str:
    if response.charset_encoding:
        return response.text
    try:
        return response.content.decode("utf-8")
    except UnicodeDecodeError:
        return response.content.decode("windows-1252")


def fetch_source(spec: SourceSpec, raw_dir: Path, client: httpx.Client) -> list[Path]:
    target = raw_dir / spec.code
    target.mkdir(parents=True, exist_ok=True)
    host = urlsplit(spec.url).hostname
    response = _get(client, spec.url, host)
    pages = [(spec.url, _decode(response))]
    if spec.follow_pages:
        # Long codes are split into _pr001, _pr002 ... pages that each link onwards, so keep
        # following links until no page reveals a new one.
        seen = {spec.url}
        queue = page_links(pages[0][1], spec.url)
        while queue and len(pages) < MAX_PAGES:
            link = queue.pop(0)
            if link in seen:
                continue
            seen.add(link)
            if urlsplit(link).hostname != host:
                continue  # page links only ever point at the same compilation
            time.sleep(PAUSE_SECONDS)
            html = _decode(_get(client, link, host))
            pages.append((link, html))
            queue.extend(found for found in page_links(html, spec.url) if found not in seen)
        pages[1:] = sorted(pages[1:], key=lambda item: item[0])
    written = []
    for index, (url, html) in enumerate(pages):
        path = target / f"{index:03d}.html"
        path.write_text(f"<!-- source: {url} -->\n{html}", "utf-8")
        written.append(path)
    return written


def fetch_all(
    raw_dir: Path, sources: list[SourceSpec] | None = None
) -> tuple[dict[str, int], dict[str, str]]:
    """Download every source; one failing source does not stop the others."""
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        for spec in sources or load_sources():
            try:
                counts[spec.code] = len(fetch_source(spec, raw_dir, client))
            except httpx.HTTPError as exc:
                errors[spec.code] = f"{type(exc).__name__}: {exc}"
    return counts, errors


def build_document(spec: SourceSpec, raw_dir: Path, retrieved_on: date | None) -> CorpusDocument:
    pages = sorted((raw_dir / spec.code).glob("*.html"))
    if not pages:
        raise FileNotFoundError(f"no downloaded pages for {spec.code}; run `laboral corpus fetch`")
    html = [page.read_text("utf-8") for page in pages]
    base_url = spec.url.replace("http://", "https://", 1)  # older specs used http
    articles = parse_html(html, base_url=base_url)
    if spec.drop_cst_amendments:
        articles = [a for a in articles if not _CST_AMENDMENT.match(a.text)]
    return CorpusDocument(
        code=spec.code,
        title=spec.title,
        source_url=base_url,
        retrieved_on=retrieved_on,
        articles=articles,
    )


def build_all(raw_dir: Path, out_dir: Path, retrieved_on: date | None = None) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for spec in load_sources():
        if not any((raw_dir / spec.code).glob("*.html")):
            continue  # not downloaded; `corpus fetch` already reported why
        document = build_document(spec, raw_dir, retrieved_on or local_today())
        path = out_dir / f"{spec.code}.json"
        path.write_text(
            json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=1) + "\n",
            "utf-8",
        )
        counts[spec.code] = len(document.articles)
    if not counts:
        raise FileNotFoundError(f"no downloaded pages in {raw_dir}; run `laboral corpus fetch`")
    return counts


def load_corpus(corpus_dir: Path) -> list[CorpusDocument]:
    return [
        CorpusDocument.model_validate_json(path.read_text("utf-8"))
        for path in sorted(corpus_dir.glob("*.json"))
    ]
