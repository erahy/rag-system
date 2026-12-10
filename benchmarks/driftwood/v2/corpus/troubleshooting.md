# Troubleshooting

## "database is locked" errors

This error means a connection waited longer than the busy timeout for a lock. Common causes:

- Too many worker processes for the disk. Each claim is a short write; on slow disks, more than
  about eight processes writing at once queue up behind each other.
- A long-running transaction in your own code that holds the database open.
- A cloud storage client or antivirus scanner holding the file.

Raise `DRIFTWOOD_BUSY_TIMEOUT` first. If the errors continue, reduce the number of worker
processes and raise their concurrency instead, which keeps the same throughput with fewer
writers.

## Jobs that run twice

Delivery is at least once. A job runs again when its worker loses the lease, for example because
the machine was suspended or the process was killed. Make tasks idempotent, for example by
recording a unique job key in your own database before performing side effects.

## Jobs stuck in the running state

A job shown as running with an expired lease will be picked up by the next worker that polls.
If no worker is running, it stays that way. Start a worker, or run `driftwood leases release`
to make every expired lease ready immediately.

## Clock changes

Lease expiry uses the database host's monotonic clock where available and the wall clock
otherwise. If the system clock jumps forward, leases can expire early and jobs may run twice.
Keep hosts synchronised with NTP.

## Enabling debug logs

Set `DRIFTWOOD_LOG_LEVEL=DEBUG` to log every claim, lease renewal and state change. The logs
include the job id, queue and attempt number.
