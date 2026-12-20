import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from playwright.sync_api import sync_playwright

from lead_enrichment.__main__ import main
from lead_enrichment.crawl import DOM, CrawlResult, PageData, page_priority, site_url
from lead_enrichment.evidence import CONTEXT_LIMIT, build_context, contacts_from, verify_quote
from lead_enrichment.llm import extract
from lead_enrichment.models import Citation, Lead, Usage
from lead_enrichment.pipeline import enrich


def sample_page() -> PageData:
    return PageData(
        url="https://example.com/team", title="Our team", description="",
        lines=["Ada Lovelace", "Chief Technology Officer", "Tools for software teams"],
        links=[("https://www.linkedin.com/in/adalovelace?trk=example", "LinkedIn"),
               ("mailto:support%40example.com?subject=Help", "Support")],
        text="support@example.com ada@example.com sales@other.example privacy@example.com",
    )


class EvidenceTests(unittest.TestCase):
    def test_normalizes_same_site_links_and_ranks_team_pages(self):
        base = "https://www.example.com/"
        self.assertEqual(site_url("/company/team/?ref=footer#staff", base, "example.com"),
                         "https://www.example.com/company/team")
        self.assertIsNone(site_url("https://example.com.bad.com/team", base, "example.com"))
        self.assertIsNone(site_url("https://www.example.com:8080/team", base, "example.com"))
        self.assertGreater(page_priority(base + "company/team"), page_priority(base + "customers"))
        self.assertGreater(page_priority(base + "examplecon-2026"), page_priority(base + "jobs"))

    def test_contacts_are_deduplicated_first_party_role_inboxes(self):
        emails = [point.email for point in contacts_from([sample_page()] * 2, "example.com")]
        self.assertEqual(emails, ["support@example.com", "privacy@example.com"])

    def test_excerpts_have_a_hard_budget_and_require_real_quotes(self):
        pages = [sample_page() for _ in range(10)]
        for i, page in enumerate(pages):
            page.lines.extend(f"Line {i}-{j} " + "text " * 100 for j in range(35))
        context, sources = build_context(pages)
        self.assertLessEqual(len(context), CONTEXT_LIMIT)
        self.assertEqual(context.count("Tools for software teams"), 1)
        citation = Citation(source_id="P1", first_line=2, last_line=3)
        self.assertEqual(verify_quote(citation, sources).quote, "Ada Lovelace Chief Technology Officer")
        self.assertIsNone(verify_quote(Citation(source_id="P1", first_line=2, last_line=200), sources))


class PipelineTests(unittest.TestCase):
    def test_validates_extraction_and_resolves_profile_from_official_source(self):
        result = {
            "company_overview": None,
            "target_audience": {"description": "Software teams", "evidence": [
                {"source_id": "P1", "first_line": 4, "last_line": 4}]},
            "leadership": [
                {"name": "Ada Lovelace", "role": "Chief Technology Officer", "linkedin_url": None,
                 "evidence": {"source_id": "P1", "first_line": 2, "last_line": 3}},
                {"name": "Wrong Person", "role": "CEO", "linkedin_url": None,
                 "evidence": {"source_id": "P1", "first_line": 4, "last_line": 4}},
            ],
        }

        def model_reply(request):
            self.assertEqual(request.url.path, "/api/chat")
            self.assertEqual(json.loads(request.content)["format"]["type"], "object")
            return httpx.Response(200, json={"message": {"content": json.dumps(result)},
                                             "prompt_eval_count": 300, "eval_count": 50})

        with patch("lead_enrichment.pipeline.crawl", return_value=CrawlResult([sample_page()], [], 1)), \
                httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(model_reply)) as client:
            lead = enrich(None, client, "example.com", "test-model", 1)
        self.assertEqual(lead.status, "partial")
        self.assertEqual(lead.data_confidence_score, 0.70)
        self.assertEqual(len(lead.leadership), 1)
        self.assertEqual(lead.leadership[0].linkedin_url, "https://www.linkedin.com/in/adalovelace")
        self.assertEqual(lead.usage.input_tokens, 300)

    def test_validation_failure_is_retried_and_usage_accumulated(self):
        valid = {"company_overview": None, "target_audience": None, "leadership": []}
        responses = iter([dict(valid, extra="invalid"), valid])

        def reply(_):
            return httpx.Response(200, json={"message": {"content": json.dumps(next(responses))},
                                             "prompt_eval_count": 20, "eval_count": 10})

        usage = Usage(model="test-model")
        with patch("lead_enrichment.llm.sleep"), \
                httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(reply)) as client:
            result, error = extract(client, "test", "example.com", usage)
        self.assertIsNotNone(result)
        self.assertIsNone(error)
        self.assertEqual((usage.requests, usage.input_tokens, usage.output_tokens), (2, 40, 20))

    def test_batch_saves_completed_domains_after_failure(self):
        result = Lead(domain="example.com", status="partial", usage=Usage(model="test-model"))
        with tempfile.TemporaryDirectory() as directory, patch("lead_enrichment.__main__.sync_playwright"), \
                patch("lead_enrichment.__main__.enrich", side_effect=[RuntimeError("test failure"), result]), \
                self.assertLogs("lead_enrichment.__main__"):
            output = Path(directory) / "out.json"
            self.assertEqual(main(["bad.invalid", "example.com", "-o", str(output)]), 0)
            rows = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual([row["status"] for row in rows], ["error", "partial"])


class BrowserTests(unittest.TestCase):
    def test_dom_reads_javascript_rendered_text_without_navigation(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.set_content("""<nav><p>Navigation noise</p></nav><main></main>
                <script>setTimeout(() => document.querySelector('main').innerHTML =
                '<h1>Rendered company profile</h1><p>Dynamic product description</p>', 30)</script>""")
            page.get_by_role("heading", name="Rendered company profile").wait_for()
            self.assertEqual(page.evaluate(DOM)["lines"], ["Rendered company profile", "Dynamic product description"])
            browser.close()

    def test_dom_keeps_team_and_excludes_investor_bios(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.set_content("""<main><h2>Our investors</h2><h3>Individual investors</h3>
                <p>Investor Name</p><p>Other Company Founder</p>
                <h2>Our team</h2><p>Ada Lovelace</p><p>Chief Technology Officer</p></main>""")
            self.assertEqual(page.evaluate(DOM)["lines"], ["Our team", "Ada Lovelace", "Chief Technology Officer"])
            browser.close()
