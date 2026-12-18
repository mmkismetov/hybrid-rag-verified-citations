# Production Incident Response Runbook

**Document ID:** doc-ops-inc-003  
**Audience:** All Employees (`employee`)

## Severity Levels

- **SEV-1 (Critical):** Complete customer-facing outage or active data integrity risk. Page escalation policy `PD-CORE-ONCALL` immediately.
- **SEV-2 (High):** Degraded performance affecting more than 10% of API traffic without full outage.

## Communication Protocol

1. Open a dedicated incident channel using the naming convention `#inc-YYYYMMDD-slug`.
2. Assign an Incident Commander (IC) within 10 minutes of declaration.
3. During a SEV-1 incident, publish external status page updates at least every 30 minutes until resolved.

## Post-Mortem Requirements

A blameless post-mortem document must be completed within 48 hours of incident resolution using template `PM-TMPL-09`. Action items tagged `P0-FOLLOWUP` must be scheduled into the next sprint.
