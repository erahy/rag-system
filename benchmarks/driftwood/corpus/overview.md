# Driftwood overview

Driftwood is a durable job queue for Python services that stores jobs in a single SQLite file.
It is meant for applications that need background work to survive restarts but do not want to
run a separate broker such as Redis or RabbitMQ.

## Core ideas

A producer enqueues a job by naming a registered task and passing JSON-serializable arguments.
The job is written to the database before `enqueue` returns, so a crash immediately afterwards
does not lose it.

A worker process polls the queue, claims the oldest ready job and runs the task. Claiming a job
sets a lease. While the lease is held, no other worker can claim the same job. When the task
returns, the worker marks the job as done in the same transaction that releases the lease.

If a worker dies while holding a lease, the lease expires and the job becomes ready again. This
gives at-least-once delivery: a task can run more than once, so tasks should be idempotent.

## Queues and priorities

Every job belongs to a named queue; the default queue is called `default`. Workers can listen on
several queues at once and take jobs from them in the order the queues are listed. Within one
queue, jobs with a higher priority number run first, and jobs with equal priority run in the
order they were enqueued.

## What Driftwood is not

Driftwood does not distribute work across machines that do not share a filesystem. SQLite
locking over network filesystems such as NFS is unreliable, so the database file must live on a
local disk. For multi-host deployments, use a broker-based queue instead.
