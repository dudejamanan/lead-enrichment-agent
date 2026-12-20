import logging
import re

import httpx
from playwright.sync_api import Browser

from .crawl import company_conference, crawl
from .evidence import Source, build_context, contacts_from, leadership_context, normalized, verified_profile, verify_quote
from .llm import extract
from .models import Coverage, Lead, Leader, Person, Usage

log = logging.getLogger(__name__)


def qualify_leaders(people: list[Person], sources: dict[str, Source], lead: Lead) -> list[Leader]:
    leaders: dict[str, Leader] = {}
    for person in people:
        source = sources.get(person.evidence.source_id)
        if not source or not source.leadership_page:
            continue
        evidence = verify_quote(person.evidence, sources)
        quote = normalized(evidence.quote) if evidence else ""
        if company_conference(source.url):
            brand = re.escape(lead.domain.split(".", 1)[0])
            if not re.search(rf"(?:@\s*|\bat\s+){brand}\b", quote):
                continue
        name = normalized(person.name)
        if not evidence or name not in quote or normalized(person.role) not in quote:
            lead.issues.append(f"Leadership evidence could not be verified for {person.name}")
            continue
        linkedin_url = verified_profile(person, source)
        if name not in leaders or (linkedin_url and not leaders[name].linkedin_url):
            leaders[name] = Leader(name=person.name, role=person.role, linkedin_url=linkedin_url, evidence=evidence)
    return list(leaders.values())


def enrich(browser: Browser, client: httpx.Client, domain: str, model: str, max_pages: int) -> Lead:
    crawled = crawl(browser, domain, max_pages)
    lead = Lead(
        domain=domain,
        status="error",
        usage=Usage(model=model),
        issues=crawled.issues,
        pages_crawled=[page.url for page in crawled.pages],
        pages_attempted=crawled.attempts,
    )
    lead.contact_points = contacts_from(crawled.pages, domain)
    context, sources = build_context(crawled.pages)
    lead.context_characters = len(context)
    if not context:
        lead.issues.append("No usable website content for extraction")
    else:
        log.info("  Extracting from %d pages (%d characters) using %s", len(sources), len(context), model)
        extraction, issue = extract(client, context, domain, lead.usage)
        if issue:
            lead.issues.append(issue)
        if extraction:
            if extraction.company_overview:
                overview = extraction.company_overview
                lead.overview_evidence = [item for citation in overview.evidence
                                          if (item := verify_quote(citation, sources))]
                if lead.overview_evidence and all(overview.sentences):
                    lead.company_overview = " ".join(sentence.rstrip(".!?") + "." for sentence in overview.sentences)
                else:
                    lead.issues.append("Overview evidence could not be verified")
            if extraction.target_audience:
                audience = extraction.target_audience
                lead.audience_evidence = [item for citation in audience.evidence
                                          if (item := verify_quote(citation, sources))]
                if lead.audience_evidence:
                    lead.target_audience = audience.description
                else:
                    lead.issues.append("Audience evidence could not be verified")

            lead.leadership = qualify_leaders(extraction.leadership, sources, lead)
            if not lead.leadership and (focused := leadership_context(sources)):
                log.info("  Checking company pages for leadership")
                followup, issue = extract(client, focused, domain, lead.usage, leadership_only=True)
                if followup:
                    lead.leadership = qualify_leaders(followup.leadership, sources, lead)
                if issue:
                    lead.issues.append(issue)

    lead.coverage = Coverage(
        overview=bool(lead.company_overview), audience=bool(lead.target_audience),
        public_contact=bool(lead.contact_points), leadership=bool(lead.leadership),
        linkedin=any(person.linkedin_url for person in lead.leadership),
    )
    lead.data_confidence_score = lead.coverage.score()
    if lead.data_confidence_score >= 0.95:
        lead.status = "ok"
    elif lead.data_confidence_score:
        lead.status = "partial"
    return lead
