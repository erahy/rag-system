# Changelog

## 2.2.0

- Added `driftwood leases release` to make expired leases ready without waiting for a poll.
- The cleanup task now also deletes expired dead-letter entries.

## 2.1.0

- Added job priorities within a queue. Existing jobs get priority 0.
- Added the `metrics` extra with a Prometheus exporter.

## 2.0.0

- Removed the experimental Redis backend; SQLite is now the only storage backend.
- Python 3.11 is now the minimum supported version.
- `max_retries` was renamed to `max_attempts` and now counts the first run.

## 1.4.0

- Added `driftwood.PermanentError` for failures that should skip the remaining attempts.
