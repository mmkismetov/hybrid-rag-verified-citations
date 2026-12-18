# Corporate VPN & IT Access Policy

**Document ID:** doc-it-vpn-001  
**Audience:** All Employees (`employee`)

## VPN Client & Key Rotation

All corporate laptops must connect through the managed WireGuard VPN before accessing internal staging or production dashboards. WireGuard client keys must be rotated every 90 days via the Self-Service IT Portal. Split-tunneling is strictly prohibited on company-issued devices.

## Troubleshooting Error Codes

- **ERR_VPN_403**: Indicates an expired or revoked device certificate. Run `it-cert-renew --force` and re-authenticate with SSO.
- **ERR_MFA_502**: Indicates a hardware token timeout against the identity provider. Retry after 60 seconds or switch to your backup `YubiKey 5C`.

## IT Helpdesk SLAs

- **P1 (Account Lockout / VPN Outage):** Initial response within 30 minutes, 24/7.
- **P2 (Software Access / Hardware Token Replacement):** Initial response within 4 business hours.
- Lost or damaged `YubiKey 5C` tokens must be reported immediately to `it-helpdesk@internal.example` for revocation.
