import logging
import re
from dataclasses import dataclass
from html import unescape
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import Browser, BrowserContext, Error, TimeoutError

log = logging.getLogger(__name__)

PAGE_TERMS = {
    "leadership": 100, "team": 100, "about": 95, "company": 90,
    "founders": 95, "press": 93, "series": 92, "funding": 92,
    "contact": 86, "pricing": 80, "support": 78, "sales": 77,
    "brand": 74, "enterprise": 65, "conference": 63, "events": 62,
    "careers": 55, "customers": 50,
}
FALLBACKS = {"/about": 53, "/contact": 52, "/team": 51, "/company": 50, "/support": 57, "/pricing": 56}
BOT_TITLES = re.compile(r"just a moment|access denied|verify (?:you|that)|attention required|captcha", re.I)
DOMAIN = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")

DOM = """() => {
    const noise = 'nav, header nav, footer, aside, script, style, svg, noscript, '
        + '[role=navigation], [role=dialog], [aria-hidden=true], [hidden], template';
    const root = document.querySelector('main, [role=main], article') || document.body;
    const clean = text => (text || '').replace(/\\s+/g, ' ').trim();
    const visible = node => node.getClientRects().length && getComputedStyle(node).visibility === 'visible';
    const blocks = 'h1,h2,h3,h4,h5,p,li,dt,dd,blockquote,td,th,div,section';
    const lines = new Set();
    let investorHeading = null;
    for (const node of root.querySelectorAll(blocks)) {
        if (node.closest(noise) || !visible(node) || node.querySelector(blocks)) continue;
        const line = clean(node.innerText);
        if (/^H[1-5]$/.test(node.tagName)) {
            const level = Number(node.tagName[1]);
            if (investorHeading !== null && level <= investorHeading) investorHeading = null;
            if (/^(?:(?:our|individual|angel|institutional) )?investors$/i.test(line)) {
                investorHeading = investorHeading === null ? level : Math.min(investorHeading, level);
            }
        }
        if (investorHeading !== null) continue;
        if (line.length >= 3) lines.add(line.slice(0, 700));
        if (lines.size === 200) break;
    }
    const anchors = [...document.querySelectorAll('a[href]')].filter(visible);
    return {
        title: clean(document.title).slice(0, 180),
        description: clean(document.querySelector('meta[name=description]')?.content).slice(0, 350),
        lines: [...lines],
        links: anchors.slice(0, 600).map(a => [a.href, clean(a.innerText || a.getAttribute('aria-label'))]),
        text: document.body.innerText.slice(0, 100000),
    };
}"""


@dataclass
class PageData:
    url: str
    title: str
    description: str
    lines: list[str]
    links: list[tuple[str, str]]
    text: str


@dataclass
class CrawlResult:
    pages: list[PageData]
    issues: list[str]
    attempts: int


def normalize_domain(value: str) -> str:
    domain = value.strip().lower().removeprefix("www.").rstrip(".")
    if not DOMAIN.fullmatch(domain) or domain.endswith((".localhost", ".local", ".internal", ".test")):
        raise ValueError("expected a public company domain such as example.com")
    return domain


def site_url(href: str, base: str, domain: str) -> str | None:
    try:
        parsed = urlsplit(urljoin(base, href))
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {domain, f"www.{domain}"}:
            return None
        if parsed.username or parsed.password or parsed.port not in {None, 80, 443}:
            return None
    except ValueError:
        return None
    path = parsed.path.rstrip("/") or "/"
    if path.count("/") > 3 or "." in path.rsplit("/", 1)[-1]:
        return None
    return parsed._replace(path=path, query="", fragment="").geturl()


def company_conference(url: str) -> bool:
    parsed = urlsplit(url)
    brand = (parsed.hostname or "").removeprefix("www.").split(".", 1)[0]
    return bool(brand and re.fullmatch(rf"/{re.escape(brand)}-?con(?:f(?:erence)?)?-20[0-9]{{2}}", parsed.path))


def page_priority(url: str, label: str = "") -> int:
    path = urlsplit(url).path.lower()
    if company_conference(url):
        return 90
    if re.search(r"/(docs|dashboard|changelog|legal|templates|integrations|community)(/|$)", path):
        return 0
    path_words = set(re.findall(r"[a-z]+", path.rsplit("/", 1)[-1]))
    label_words = set(re.findall(r"[a-z]+", label.lower()))
    if path.startswith("/blog") and not {"founders", "leadership", "series", "funding"} & (path_words | label_words):
        return 0
    path_score = max((PAGE_TERMS.get(word, 0) for word in path_words), default=0)
    label_score = max((PAGE_TERMS.get(word, 0) for word in label_words), default=0)
    penalty = 7 * max(0, path.count("/") - 1)
    if re.match(r"^/[a-z]{2}(?:-[a-z]{2})?/", path):
        penalty += 40
    return max(path_score, label_score - 15, 0) - penalty


def sitemap_candidates(context: BrowserContext, homepage: str, domain: str) -> list[tuple[str, int]]:
    # A small supplement for sites whose menus omit their company or support pages.
    try:
        response = context.request.get(urljoin(homepage, "/sitemap.xml"), timeout=3500, max_redirects=0)
        try:
            if not response.ok or len(response.body()) > 1_000_000:
                return []
            sitemap = response.text()
        finally:
            response.dispose()
    except Error:
        return []

    candidates = {}
    for location in re.findall(r"<loc>\s*([^<]+?)\s*</loc>", sitemap):
        url = site_url(unescape(location), homepage, domain)
        if url is None:
            continue
        path = urlsplit(url).path
        if path.count("/") > 1 and not path.startswith(("/company/", "/blog/")):
            continue
        priority = page_priority(url)
        if priority >= 70:
            candidates[url] = priority - 8
    return sorted(candidates.items(), key=lambda item: item[1], reverse=True)[:4]


def crawl(browser: Browser, domain: str, max_pages: int, timeout_ms: int = 9000) -> CrawlResult:
    home = f"https://{domain}/"
    pending = {home: 1000, **{urljoin(home, path): priority for path, priority in FALLBACKS.items()}}
    visited: set[str] = set()
    issues: list[str] = []
    pages: list[PageData] = []
    attempts = 0

    context = browser.new_context(accept_downloads=False, service_workers="block")
    try:
        def route_request(route):
            request = route.request
            if request.resource_type in {"image", "media", "font"}:
                route.abort()
            elif request.resource_type == "document" and site_url(request.url, home, domain) is None:
                route.abort()
            else:
                route.continue_()

        context.route("**/*", route_request)
        tab = context.new_page()
        while pending and attempts < max_pages:
            url = max(pending, key=pending.__getitem__)
            pending.pop(url)
            path = urlsplit(url).path
            if path in visited:
                continue
            visited.add(path)
            attempts += 1
            log.info("  Fetch %s", url)
            try:
                response = tab.goto(url, wait_until="commit", timeout=timeout_ms)
                if response is None or response.status >= 400:
                    status = response.status if response else "no response"
                    issues.append(f"{url} - {status}")
                    if status == 429:
                        break
                    continue
                final_url = site_url(tab.url, home, domain)
                if final_url is None:
                    issues.append(f"{url} - redirected off site")
                    continue
                if urlsplit(final_url).path != path and urlsplit(final_url).path in visited:
                    continue
                try:
                    tab.wait_for_function(
                        """() => {
                            const main = document.querySelector('main, [role=main], article');
                            return main ? main.innerText.trim().length >= 150
                                : !!document.querySelector('h1, h2') && document.body.innerText.trim().length >= 150;
                        }""",
                        timeout=min(timeout_ms, 6000),
                    )
                except TimeoutError:
                    pass
                data = tab.evaluate(DOM)
                if BOT_TITLES.search(data["title"]) or data["title"].lower().startswith("404"):
                    issues.append(f"{url} - blocked or error page ({data['title']})")
                    continue
                if not data["lines"] and not data["description"]:
                    issues.append(f"{url} - no usable text")
                    continue
            except TimeoutError:
                issues.append(f"{url} - navigation timed out")
                continue
            except Error as exc:
                issues.append(f"{url} - {str(exc).splitlines()[0]}")
                continue

            visited.add(urlsplit(final_url).path)
            pages.append(PageData(url=final_url, **data))
            for href, label in data["links"]:
                candidate = site_url(href, final_url, domain)
                if candidate is None or urlsplit(candidate).path in visited:
                    continue
                priority = page_priority(candidate, label)
                if priority > 0:
                    pending[candidate] = max(priority, pending.get(candidate, 0))
            if path == "/" and max_pages > 1:
                for candidate, priority in sitemap_candidates(context, final_url, domain):
                    pending.setdefault(candidate, priority)
    finally:
        context.close()

    return CrawlResult(pages, issues, attempts)
