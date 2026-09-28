"""Gold evaluation set.

Per the article: "MTEB won't predict domain performance. Score mean
reciprocal rank and normalized discounted cumulative gain (nDCG) on an
annotated gold set." This is that gold set for the sample corpus: each
item names the tenant, the query, which document(s) should be in the
retrieved top-k, and a short reference answer for generation-quality
scoring.

Also doubles as the regression suite the article recommends: "Fixing
data pays most; add each fixed query to the test suite" — a query
logged via `/v1/feedback` with a negative rating is meant to graduate
into this list once its root cause is fixed, so the same failure can't
silently reappear.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GoldItem:
    query: str
    tenant_id: str
    relevant_doc_filenames: list[str]  # any chunk from these files counts as relevant
    reference_answer_contains: list[str]  # substrings expected in a correct answer
    category: str = "general"


GOLD_SET: list[GoldItem] = [
    GoldItem(
        query="How many days of PTO do employees get per year?",
        tenant_id="acme",
        relevant_doc_filenames=["hr_policy.md"],
        reference_answer_contains=["20 days"],
        category="hr",
    ),
    GoldItem(
        query="What is Acme's parental leave policy?",
        tenant_id="acme",
        relevant_doc_filenames=["hr_policy.md"],
        reference_answer_contains=["16 weeks"],
        category="hr",
    ),
    GoldItem(
        query="How long do I have to report a security incident?",
        tenant_id="acme",
        relevant_doc_filenames=["security_policy.md"],
        reference_answer_contains=["one hour"],
        category="security",
    ),
    GoldItem(
        query="What are the password requirements for admin accounts?",
        tenant_id="acme",
        relevant_doc_filenames=["security_policy.md"],
        reference_answer_contains=["14 characters", "180 days"],
        category="security",
    ),
    GoldItem(
        query="How does the canary rollout work for production deploys?",
        tenant_id="acme",
        relevant_doc_filenames=["engineering_runbook.md"],
        reference_answer_contains=["5%", "15 minutes"],
        category="engineering",
    ),
    GoldItem(
        query="How do I roll back a bad production deploy?",
        tenant_id="acme",
        relevant_doc_filenames=["engineering_runbook.md"],
        reference_answer_contains=["rollback.sh"],
        category="engineering",
    ),
    GoldItem(
        query="What does the Growth pricing tier cost and what does it include?",
        tenant_id="acme",
        relevant_doc_filenames=["product_faq.md"],
        reference_answer_contains=["$79"],
        category="product",
    ),
    GoldItem(
        query="What is Acme's platform uptime SLA for Enterprise customers?",
        tenant_id="acme",
        relevant_doc_filenames=["product_faq.md"],
        reference_answer_contains=["99.9%"],
        category="product",
    ),
    GoldItem(
        query="How many days of PTO do Globex employees get?",
        tenant_id="globex",
        relevant_doc_filenames=["hr_policy.md"],
        reference_answer_contains=["15 days", "22 days"],
        category="hr",
    ),
    GoldItem(
        query="How often must Globex passwords be rotated?",
        tenant_id="globex",
        relevant_doc_filenames=["security_policy.md"],
        reference_answer_contains=["90 days"],
        category="security",
    ),
    GoldItem(
        query="What is Globex's deployment schedule?",
        tenant_id="globex",
        relevant_doc_filenames=["engineering_runbook.md"],
        reference_answer_contains=["Wednesday", "Thursday"],
        category="engineering",
    ),
    GoldItem(
        query="What is Globex's uptime SLA and what happens if it's missed?",
        tenant_id="globex",
        relevant_doc_filenames=["product_faq.md"],
        reference_answer_contains=["99.95%"],
        category="product",
    ),
    # --- Harder cases: probing the grounding gate and decomposition ---
    GoldItem(
        query="Does Acme offer a company-sponsored gym membership or wellness stipend?",
        tenant_id="acme",
        relevant_doc_filenames=[],  # genuinely not covered by the corpus
        reference_answer_contains=["couldn't find"],
        category="refusal",
    ),
    GoldItem(
        query="What is the difference between Sev1 and Sev2 incidents and how fast must on-call acknowledge a page?",
        tenant_id="acme",
        relevant_doc_filenames=["engineering_runbook.md"],
        reference_answer_contains=["5 minutes"],
        category="decomposition",
    ),
]
