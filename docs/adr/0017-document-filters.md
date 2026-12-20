# ADR 0017: Filters on document fields resolve to document ids

- Status: accepted
- Date: 2026-12-20
- Amends: ADR 0003 (its note that filtering on document fields has to wait)

## Context

`filters` matched chunk metadata and `document_id` only. What a reader actually knows about a
document is its file name, its title and its format, and none of those are on chunks. The one usable
document key, `document_id`, is a hash that differs between machines.

## Decisions

1. **`source`, `media_type` and `title` are looked up in the loaded documents and replaced by the ids
   of the documents that match** (`rag_system.documents.resolve_filter`). The stores and retrievers
   only learn one new thing: `document_id` may be a set, and any member satisfies it.
2. **Nothing is copied onto chunks.** Chunk ids do not depend on metadata and `index` skips ids it
   already holds, so existing pgvector collections would have been left without the new keys. This is
   the reason pages are not on chunks either (ADR 0016).
3. **A filter takes the value a response shows.** `source` is the label relative to the corpus folder,
   not the absolute path, which the API never reveals. `title: null` selects documents shown without
   a title.
4. **The three names are reserved.** They hide chunk metadata of the same name; no chunker writes any.
5. **No match is an empty result, not an error**, as for every other filter. `/ask` then declines
   without calling the model.
6. `ask` gets the same filters as `--filter KEY=VALUE`. Values are strings, which covers every key
   there is today. `evaluate` does not: a filtered run is not comparable with the recorded rows.

## Consequences

- Matches are exact and case-sensitive: no prefixes (a folder), lists or ranges. A misspelled key
  matches nothing, because the keys chunk metadata can have are not known in advance.
- Each filtered request scans the documents in memory, which is small next to the search itself.
- With the pgvector store the ids go into the query as one array parameter.
- BM25 statistics still cover the whole index (ADR 0005), so a filter does not change scores.
