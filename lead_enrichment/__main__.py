import argparse
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from dotenv import load_dotenv
from playwright.sync_api import Error, sync_playwright

from .crawl import normalize_domain
from .models import Lead, Usage
from .pipeline import enrich

log = logging.getLogger(__name__)


def save_output(path: Path, results: list[Lead]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [result.model_dump(mode="json") for result in results]
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(body, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        except Exception:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Enrich public company domains with verified website evidence.")
    parser.add_argument("domains", nargs="+", help="Company domains, separated by spaces")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.json"))
    parser.add_argument("--max-pages", type=int, default=8, choices=range(1, 17), metavar="1-16")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    model = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    results: list[Lead] = []
    seen: set[str] = set()
    with sync_playwright() as playwright, httpx.Client(base_url=base_url, timeout=180, trust_env=False) as client:
        try:
            browser = playwright.chromium.launch()
        except Error:
            log.error("Could not launch Chromium. Run `python -m playwright install chromium`.")
            return 2
        for value in args.domains:
            usage = Usage(model=model)
            try:
                domain = normalize_domain(value)
            except ValueError as exc:
                lead = Lead(domain=value, status="error", usage=usage, issues=[str(exc)])
            else:
                if domain in seen:
                    continue
                seen.add(domain)
                log.info("%s", domain)
                try:
                    lead = enrich(browser, client, domain, model, args.max_pages)
                except Exception as exc:
                    log.exception("  Unexpected domain failure")
                    lead = Lead(domain=domain, status="error", usage=usage,
                                issues=[f"Unexpected failure: {type(exc).__name__}"])
            results.append(lead)
            save_output(args.output, results)
            log.info("  %s | confidence %.2f | %d contacts | %d leaders | %d input / %d output tokens | $%.2f API",
                     lead.status, lead.data_confidence_score, len(lead.contact_points), len(lead.leadership),
                     lead.usage.input_tokens, lead.usage.output_tokens, lead.usage.estimated_api_cost_usd)

    log.info("Saved %d result(s) to %s", len(results), args.output)
    return 0 if any(result.status != "error" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
