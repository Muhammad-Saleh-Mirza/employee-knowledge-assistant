# Globex Industries Engineering Runbook

## Deployment Process

Globex deploys on a fixed weekly train: changes merged to `main` by Wednesday 12pm are bundled, go through a full regression suite overnight, and deploy to production Thursday morning with two required approvals — one from the owning team's lead and one from the release manager. There is no continuous deployment; hotfixes for Sev1 issues are the only exception and follow an expedited single-approval path.

## Rollback Procedure

A Globex rollback requires filing a change request in the deployment system, which the release manager approves before `deploy rollback <version>` can run; this typically takes 20-30 minutes end to end, including approval. Because deploys are weekly, rollbacks are rare but are treated as a mandatory postmortem trigger regardless of customer impact.

## On-Call

On-call at Globex is a dedicated rotation staffed by a subset of senior engineers on a monthly (not weekly) rotation, with a required 24/7 pager and a 10-minute acknowledgment SLA at all times, not just business hours. On-call engineers receive a flat monthly stipend of $2,000 rather than per-incident compensation.

## Incident Severity Levels

Sev1: outage affecting any defense or government customer, or any data exposure — triggers mandatory compliance reporting in addition to the engineering postmortem. Sev2: degradation affecting commercial customers only. Sev3: cosmetic or low-impact issues. All Sev1 and Sev2 postmortems at Globex are reviewed by both Engineering leadership and Compliance before being closed.
