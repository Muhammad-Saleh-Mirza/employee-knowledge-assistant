# Acme Corp Information Security Policy

## Password and Authentication Requirements

All Acme employee accounts must use multi-factor authentication (MFA) for access to email, VPN, and any system storing customer data. Passwords must be at least 14 characters, must not reuse any of the last 10 passwords, and must be rotated every 180 days for accounts with administrative privileges. Standard user accounts do not require periodic rotation as long as MFA is enabled, per current NIST guidance.

Service accounts and API keys must be stored in the corporate secrets manager (Vault) and are prohibited from being committed to source control. Any credential found committed to a repository must be rotated within 24 hours of discovery, and the repository's history must be scrubbed.

## Data Classification

Acme classifies data into four tiers: Public, Internal, Confidential, and Restricted. Customer personally identifiable information (PII), payment data, and health information are always classified Restricted and may only be stored in approved, encrypted data stores with audit logging enabled. Restricted data must never be exported to a personal device, emailed unencrypted, or pasted into a third-party AI tool that has not been approved by Security.

## Incident Response

Any suspected security incident (unauthorized access, data exposure, malware, lost device with company data) must be reported to security@acme-example.com within one hour of discovery. The Security team follows a five-stage incident response process: Identification, Containment, Eradication, Recovery, and Post-Incident Review. A post-incident review report is published internally within 5 business days of resolution for any incident classified Severity 1 or 2.

## Vendor and Third-Party Risk

Any new vendor that will process Restricted or Confidential data must complete a security questionnaire and pass a review by the Security team before a contract is signed. Vendors are re-reviewed annually. SOC 2 Type II reports are required for any vendor handling customer PII.
