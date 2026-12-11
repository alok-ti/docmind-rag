# Deployment Policy

## Change preparation
Every production deployment must reference an approved pull request, pass continuous integration, and identify an owner. Database changes must be backward compatible with both the old and new application versions during rollout. Document the rollback and verification steps before release.

## Release windows
Routine releases run Monday through Thursday during the owning team's staffed hours. Avoid releases during declared freezes or active SEV1 incidents. Emergency changes require incident commander approval and a retrospective review on the next business day.

## Rollback
Monitor error rate and latency throughout the rollout. Stop or roll back if the error budget burn rate rises materially or a critical user journey fails. Notify support and record the version, decision, and time in the release channel.
