# Incident Response Runbook

## Severity and ownership
SEV1 means a complete production outage, confirmed data loss, or a security event in progress. SEV2 means a major feature is degraded for a significant group of customers. The on-call engineer declares severity and becomes incident commander until relieved.

## First fifteen minutes
Acknowledge the pager within five minutes. Open an incident channel, appoint a communications lead, and record the start time in UTC. Check the status dashboard and recent deployments before making changes. For SEV1, page the infrastructure lead and support duty manager immediately.

## Mitigation and escalation
Prefer a reversible rollback or feature flag over an untested hotfix. Capture request IDs, relevant logs, and the affected region; never paste credentials or customer data into the incident channel. If mitigation has not reduced impact after 30 minutes, escalate to the engineering director.

## Recovery and review
Confirm error rate, latency, and queue depth have returned to baseline for 15 minutes. The incident commander declares recovery and asks support to update affected customers. Publish a blameless review within two business days, with owners and due dates for follow-up actions.
