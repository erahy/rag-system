# Upgrade guide

Read the section for every release between the one you run and the one you install. Stop all
workers before an upgrade that changes the schema.

## From 2.2 to 2.3.0

- Schema version 8 adds the `error_code` column to the dead-letter table. Run `driftwood migrate`
  before starting 2.3.0 workers; until then they refuse to open the database with E1007.
- Settings can be read from `driftwood.toml`; environment variables keep working unchanged.
- `driftwood worker` gained `--burst` and `--max-jobs`.
- `DRIFTWOOD_POLL_INTERVAL` is deprecated in favour of `DRIFTWOOD_POLL_MS`, which takes whole
  milliseconds. Both are read in 2.3; when both are set, the new one wins.

## 2.3.1

- 2.3.1 fixes spurious E2107 heartbeat errors after the host resumed from sleep.
- In 2.3.1, `driftwood doctor` no longer warns about databases on RAM disks.

## 2.3.2

- The metrics server binds to 127.0.0.1 unless configured otherwise; 2.3.0 and 2.3.1 listened
  on every interface. Set `bind_address` if a scraper runs on another machine.

## 3.0.0b1 (pre-release)

- The old polling variable is gone: `DRIFTWOOD_POLL_INTERVAL` is no longer read in 3.0.
- `Queue.enqueue_many` takes a list of `JobSpec` objects instead of tuples.
- Schema version 9 stores job arguments as JSONB.
- Pip skips pre-releases unless asked; use `pip install --pre driftwood==3.0.0b1`.
- Downgrading from 3.0.0b1 to 2.3.x requires `driftwood migrate --to 8` before the older
  package is installed.
