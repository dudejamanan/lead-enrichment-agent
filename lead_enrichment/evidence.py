import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from .crawl import PageData, company_conference
from .models import Citation, Contact, Evidence, Person

CONTEXT_LIMIT = 13000
EMAIL = re.compile(r"[a-z0-9][a-z0-9._%+-]*@[a-z0-9.-]+\.[a-z]{2,63}", re.I)
GENERIC_EMAIL = re.compile(
    r"(?:hello|info|contact|sales|support|help|press|media|marketing|partners?|billing|"
    r"careers|jobs|security|privacy|legal|abuse|community|enterprise|team|feedback|general)"
    r"(?:[._+-][a-z0-9._+-]+)?$",
    re.I,
)
ROLE = re.compile(
    r"\b(?:co[- ]?founder|founder|ceo|cto|cfo|coo|chief|president|director|head of)\b",
    re.I,
)
LEADERSHIP_PAGE = re.compile(r"(?:/|[-_])(?:about|team|company|press|leadership|founders|series|funding)(?:/|[-_]|$)")


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[‐‑–—]", "-", text).split())


def linkedin_profile(href: str) -> str | None:
    try:
        parsed = urlsplit(href)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"linkedin.com", "www.linkedin.com"}:
            return None
        if parsed.username or parsed.password or parsed.port not in {None, 443, 80}:
            return None
    except ValueError:
        return None
    if not re.fullmatch(r"/in/[\w%.-]+/?", parsed.path):
        return None
    return f"https://www.linkedin.com{parsed.path.rstrip('/')}"


def contacts_from(pages: list[PageData], domain: str) -> list[Contact]:
    contacts: dict[str, Contact] = {}
    for page in pages:
        mailto = [unquote(href[7:].split("?", 1)[0]) for href, _ in page.links if href.lower().startswith("mailto:")]
        for match in EMAIL.finditer("\n".join([*mailto, page.text])):
            email = match.group().lower()
            local, host = email.split("@")
            if (host == domain or host.endswith(f".{domain}")) and GENERIC_EMAIL.fullmatch(local):
                contacts.setdefault(email, Contact(email=email, source_url=page.url))
    return list(contacts.values())


@dataclass
class Source:
    url: str
    lines: list[str]
    profiles: dict[str, list[str]]
    leadership_page: bool


def build_context(pages: list[PageData]) -> tuple[str, dict[str, Source]]:
    sources: dict[str, Source] = {}
    blocks: list[str] = []
    seen_lines: set[str] = set()
    remaining = CONTEXT_LIMIT
    for i, page in enumerate(pages, 1):
        if remaining < 400:
            break
        source_id = f"P{i}"
        path = urlsplit(page.url).path
        leadership_page = company_conference(page.url) or (
            bool(LEADERSHIP_PAGE.search(path)) and not re.search(r"contact|careers|pricing", path)
        )
        allowance = min(remaining, 2900 if leadership_page or i == 1 else 1250)
        profiles: dict[str, list[str]] = defaultdict(list)
        for href, label in page.links:
            profile = linkedin_profile(href)
            if profile and len(profiles) < 8:
                profiles[profile].append(label[:100])

        label = " (leadership source)" if leadership_page else ""
        header = f"[{source_id}] {page.url}{label}\n"
        links = "\n".join(f"LinkedIn: {url} ({', '.join(labels[:2])})" for url, labels in profiles.items())
        if len(links) > allowance // 3:
            links = ""
            profiles.clear()
        budget = allowance - len(header) - len(links) - 4
        lines = [page.title, page.description, *page.lines]
        priority = set(range(min(8, len(lines))))
        if leadership_page:
            for index, line in enumerate(lines):
                if ROLE.search(line):
                    priority.update(range(max(0, index - 1), min(len(lines), index + 3)))
        kept: dict[int, str] = {}
        for index in sorted(range(len(lines)), key=lambda n: (n not in priority, n)):
            line = lines[index].strip()
            key = normalized(line)
            if not key or key in seen_lines or len(line) + 7 > budget:
                continue
            kept[index] = line
            seen_lines.add(key)
            budget -= len(line) + 7
        excerpt = [kept[index] for index in sorted(kept)]
        if not excerpt:
            continue
        numbered = "\n".join(f"{number} | {line}" for number, line in enumerate(excerpt, 1))
        block = f"{header}{numbered}\n{links}".rstrip()
        blocks.append(block)
        sources[source_id] = Source(page.url, excerpt, dict(profiles), leadership_page)
        remaining -= len(block) + 2

    return "\n\n".join(blocks), sources


def verify_quote(citation: Citation, sources: dict[str, Source]) -> Evidence | None:
    source = sources.get(citation.source_id)
    first, last = citation.first_line, citation.last_line
    if source is None or not first <= last <= len(source.lines) or last - first > 3:
        return None
    quote = " ".join(source.lines[first - 1:last])
    return Evidence(url=source.url, quote=quote)


def leadership_context(sources: dict[str, Source]) -> str:
    excerpts = []
    remaining = 3600
    for source_id, source in reversed(list(sources.items())):
        if not source.leadership_page:
            continue
        selected = set()
        for index, line in enumerate(source.lines):
            if ROLE.search(line):
                selected.update(range(max(0, index - 1), min(len(source.lines), index + 2)))
        if not selected:
            continue
        heading = f"[{source_id}] {source.url} (leadership source)\n"
        lines = [heading]
        remaining -= len(heading)
        for index in sorted(selected):
            line = f"{index + 1} | {source.lines[index]}\n"
            if len(line) <= remaining:
                lines.append(line)
                remaining -= len(line)
        if len(lines) > 1:
            excerpts.append("".join(lines))
        if remaining < 150:
            break
    return "\n".join(excerpts)


def verified_profile(person: Person, source: Source) -> str | None:
    profile = linkedin_profile(person.linkedin_url) if person.linkedin_url else None
    name = normalized(person.name)
    parts = [part for part in re.findall(r"\w+", name) if len(part) > 1]
    candidates = sorted(source.profiles, key=lambda url: url != profile)
    for url in candidates:
        slug = normalized(unquote(url.rsplit("/", 1)[-1]))
        slug_parts = set(re.findall(r"[^\W\d_]+", slug))
        if any(name == normalized(label) for label in source.profiles[url]):
            return url
        if len(parts) >= 2 and {parts[0], parts[-1]} <= slug_parts:
            return url
        if len(parts) >= 2 and re.sub(r"[\W_]+", "", slug) == "".join(parts):
            return url
    return None
