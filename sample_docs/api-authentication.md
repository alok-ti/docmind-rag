# API Authentication Guide

## Service credentials
Production integrations authenticate using a service account bearer token in the Authorization header. Create a separate service account for each integration and grant only the scopes it needs. Tokens are secrets: store them in the approved secrets manager, never in source control or support tickets.

## Rotation
Rotate production tokens every 90 days and immediately after suspected exposure. Create the replacement token, deploy it to all callers, verify successful requests, and revoke the previous token. Track the owner and expiration date in the service inventory.

## Errors and troubleshooting
A 401 response usually indicates a missing, expired, or invalid token. A 403 indicates a valid identity lacking the required scope. Check the request ID in the gateway logs and verify the environment before issuing new credentials. Never ask a customer to send a token in plain text.
