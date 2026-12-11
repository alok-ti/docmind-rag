# Security Incident Triage

## Suspected credential exposure
Treat a credential posted to a public location as compromised. Notify the security on-call engineer immediately, revoke or rotate the credential, and preserve relevant access logs. Removing the exposed text alone does not invalidate the credential.

## Evidence handling
Record timestamps in UTC and maintain a restricted evidence log. Preserve original logs without modifying them and limit access to the response team. Do not attempt to contact an attacker or access external systems without explicit security authorization.

## Communication
The security lead coordinates legal, privacy, and customer communications. Share only verified facts and avoid including secrets or sensitive personal data in general incident channels. Track remediation owners and confirm affected credentials have been rotated before closing the incident.
