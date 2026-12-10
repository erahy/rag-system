# Error code reference

Every error Driftwood reports carries a code: the letter `E` followed by four digits. The first
digit names the subsystem: 1 for storage, 2 for leases and workers, 3 for tasks and 4 for the
command line. The code appears in the log line, in `driftwood inspect --job` output and in the
`error_code` column of the dead-letter table.

The command line exits with status 3 for any E4xxx error and status 1 for every other failure.

## Storage errors (E1xxx)

### E1007: schema version mismatch

The schema recorded in `driftwood_meta` is not the one the running release expects. Driftwood
refuses to start rather than write rows that the other schema cannot read. If the database is
older than the package, run the migration; if it is newer, upgrade the package on this host.

### E1042: write lock not acquired

E1042 is raised when a write transaction could not take the lock within `busy_timeout_ms`.
Each retry of the claim loop logs it once at warning level; it becomes an error only when the
worker gives up on the poll.

### E1093: checkpoint failed

E1093 means the write-ahead log could not be merged into the main file because the disk is full.
Enqueues keep succeeding for a while because they only append to the log, which then grows
without bound. Free space on the volume, then restart one worker to trigger a checkpoint.

### E1150: database is read-only

E1150 is raised when the process cannot write to the database file or its directory. Write
access to the file alone is not enough: SQLite must be able to create the `-wal` and `-shm`
files next to the database.

## Lease and worker errors (E2xxx)

### E2017: lease lost

E2017 means another worker claimed the job after this worker's lease expired. The late result is
discarded and the job keeps the state written by the newer claim. It usually means the task
blocked the thread that renews leases; move blocking work off that thread or raise the lease
length.

### E2107: heartbeat missed

A worker did not renew one of its leases within `heartbeat_grace_ms` of the scheduled time. The
worker logs E2107 and keeps running; the lease is lost only if it also expires.

### E2240: worker registry full

At most 64 worker processes can register against one database file. The limit is set with
`max_workers`; each registered worker adds one row that every claim reads.

## Task errors (E3xxx)

### E3001: unknown task name

E3001 is reported when the job names a task that no imported module has registered. This happens
after a task function is renamed while jobs for the old name are still queued. List the former
spelling in the `aliases` argument of the task decorator until the queue has drained.

### E3012: arguments cannot be stored

`enqueue` rejects arguments that `json.dumps` cannot encode, so nothing is stored. Convert
dates to ISO strings and sets to lists before enqueueing.

### E3055: task timed out

Recorded when a task runs past the `timeout` given to its decorator. It counts as a failed
attempt and follows the usual backoff.

### E3090: permanent failure

Recorded when a task raises `driftwood.PermanentError`; the job is dead-lettered at once.

## Command-line errors (E4xxx)

### E4004: unknown queue

Commands that take `--queue` exit with E4004 when the name has never held a job, which usually
means a typing mistake.

### E4021: backup destination exists

E4021 means `driftwood backup` will not overwrite an existing file unless `--force` is given.
