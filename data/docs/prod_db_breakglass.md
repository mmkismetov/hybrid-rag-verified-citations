# Production Database Break-Glass Procedure

**Document ID:** doc-adm-db-005  
**Audience:** Administrators Only (`admin`)

## Access Restrictions

Direct write access to the production PostgreSQL primary cluster is prohibited during normal operations. Emergency break-glass access is only permitted via bastion host `bastion-prod-01.internal` using approval code `BG-APPROVAL-2026`.

## Dual-Control & Session Limits

- Break-glass elevation requires dual-control sign-off from two Principal SREs in the security approval queue.
- Every elevated database session is hard-capped at a maximum session TTL of 45 minutes and terminates automatically upon expiration.

## Audit Logging

All SQL statements and shell commands executed through `bastion-prod-01.internal` are streamed in real time to `siem-prod-audit` with a mandatory 7-year immutable retention policy.
