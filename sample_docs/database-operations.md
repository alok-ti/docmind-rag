# Database Operations Runbook

## Connection saturation
Check active connections, waiting transactions, application pool usage, and recent deploys. Identify the service creating the excess connections before changing server limits. If user impact is ongoing, page the database on-call engineer and consider scaling down the offending worker after approval.

## Backup and restore
Production backups run daily with continuous transaction log retention according to the retention policy. The database team performs a restore exercise quarterly in an isolated environment. Verify application connectivity and data integrity after every exercise, then record the result.

## Safe migrations
Test migrations against representative data and estimate lock duration. Add nullable columns before backfilling in bounded batches. Never run destructive schema changes until all consumers have migrated and the retention requirements have been reviewed.
