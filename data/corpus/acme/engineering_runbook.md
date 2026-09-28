# Acme Corp Engineering Runbook

## Deployment Process

Acme deploys to production via a merge to the `main` branch, which triggers an automated CI pipeline: unit tests, integration tests, a security scan, and a staging deploy. A deploy to production requires one approval from a second engineer and only proceeds automatically between 8am and 4pm on weekdays, Pacific time, to ensure the on-call engineer is available if something breaks. Deploys outside that window require explicit sign-off from the on-call lead.

Production deploys use a canary rollout: the new version receives 5% of traffic for 15 minutes, and automated checks on error rate and latency must stay within threshold before the rollout proceeds to 25%, then 100%. Any threshold breach automatically halts the rollout and pages the on-call engineer.

## Rollback Procedure

If a production issue is traced to a recent deploy, the fastest path to recovery is `./scripts/rollback.sh <previous-version-tag>`, which reverts traffic to the last known-good version within about 3 minutes. Database migrations are written to be backward compatible for at least one release so a rollback never requires a corresponding schema rollback. Any rollback must be followed by an incident ticket, even if customer impact was minimal.

## On-Call

Engineering on-call rotates weekly across the platform team, with a primary and a secondary on-call engineer at all times. Primary on-call is expected to acknowledge a page within 5 minutes during business hours and 15 minutes overnight. On-call compensation is an additional $500 per week, and any incident requiring more than 2 hours of after-hours work is eligible for comp time.

## Incident Severity Levels

Sev1: complete outage or data loss, customer-facing, requires immediate all-hands response. Sev2: significant degradation affecting a subset of customers. Sev3: minor issue with a workaround available, handled during business hours. Every Sev1 and Sev2 incident requires a written postmortem within 5 business days.
