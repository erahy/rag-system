# Installing Driftwood

## Requirements

Driftwood requires Python 3.11 or newer. It has no compiled extensions and depends only on the
standard library's `sqlite3` module, which must be built against SQLite 3.35 or later because
Driftwood uses the `RETURNING` clause.

Check the SQLite version your Python uses with:

    python -c "import sqlite3; print(sqlite3.sqlite_version)"

## Installing the package

Install from the package index with pip:

    pip install driftwood

To install the optional metrics exporter as well, use the `metrics` extra:

    pip install "driftwood[metrics]"

## Creating the database

Run `driftwood init` once to create the database file and its tables. The command is safe to
run again: it creates missing tables and leaves existing data untouched. Schema upgrades between
releases are applied with `driftwood migrate`, which records the schema version in the
`driftwood_meta` table.

## Windows notes

On Windows, keep the database outside folders that are synchronised by cloud storage clients.
Those clients can hold the file open and cause intermittent locking errors. Antivirus scanners
that inspect every write can have the same effect; exclude the database directory if you see
frequent lock timeouts.
