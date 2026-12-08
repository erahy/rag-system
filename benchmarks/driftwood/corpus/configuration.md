# Configuration

Driftwood reads its settings from environment variables. Every variable has the prefix
`DRIFTWOOD_`. Settings passed directly to `Queue(...)` take precedence over the environment.

## Database

`DRIFTWOOD_DB_PATH` sets the location of the database file. The default is `driftwood.db` in
the current working directory. Driftwood always opens the database in write-ahead logging (WAL)
mode, which lets readers continue while a worker writes.

`DRIFTWOOD_BUSY_TIMEOUT` is how long a connection waits for a lock before giving up, in
milliseconds. The default is 5000 milliseconds.

## Leases and polling

`DRIFTWOOD_LEASE_SECONDS` is the length of the lease a worker takes when it claims a job. The
default lease lasts 30 seconds. A worker running a long task renews its lease every third of the
lease length, so a healthy worker never loses a job it is still processing.

`DRIFTWOOD_POLL_INTERVAL` is how often an idle worker checks for new jobs. The default poll
interval is one second. Lower values reduce latency but increase database reads.

## Retries

`DRIFTWOOD_MAX_ATTEMPTS` is the number of times a job may run before it is dead-lettered. The
default is 5 attempts, counting the first run. Set it to 1 to disable retries.

`DRIFTWOOD_RETRY_BASE_SECONDS` is the starting delay for exponential backoff; the default base
delay is 2 seconds.

## Concurrency

`DRIFTWOOD_CONCURRENCY` is the number of jobs one worker process runs at the same time, each in
its own thread. The default concurrency is 4.
