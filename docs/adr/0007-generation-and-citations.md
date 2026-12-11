# ADR 0007: Answer generation with checked citations

- Status: accepted
- Date: 2026-12-11

## Context

Retrieval works end to end (ADRs 0003 to 0006), but nothing turns retrieved chunks into an
answer. Roadmap step 11 asks for LLM generation with citations, behind a provider abstraction.
The user chose an OpenAI-compatible chat API first, with a local Ollama server as the target
(2026-12-09); the agent-orchestrator project already has a provider of that shape. No model
server or API key is available in this environment, so everything must be testable without one.
Every chunk carries exact offsets into its document's normalized text (ADR 0001), which is what
a citation should point at.

## Decisions

### 1. A synchronous `ChatModel` protocol

```python
class ChatModel(Protocol):
    @property
    def model_name(self) -> str: ...
    def complete(self, messages: Sequence[ChatMessage]) -> str: ...
```

Synchronous for the same reason as `Embedder` (ADR 0002): every caller today (the CLI, tests,
later batch answer evaluation) is synchronous, and one question makes one model call, so an
event loop would buy nothing. The FastAPI layer can run a call in its thread pool; an
`AsyncChatModel` next to this protocol is the way out if that is not enough. The orchestrator's
provider is async and returns validated structured output; here the reply is free text with
markers, so only its shape (URL, retries, `Retry-After`, `SecretStr`, strict response checks,
injectable transport and sleep) is copied, not its code. The two repositories stay independent.

### 2. One OpenAI-compatible HTTP client, strict about the reply

`OpenAICompatibleChatModel` posts `{model, messages, temperature, stream: false}` to
`{base_url}/chat/completions`. 429, 5xx and transport errors are retried with capped
exponential backoff or the server's `Retry-After`, as the embeddings client does; the small
helpers for this now live in `rag_system/_http.py` and both clients use them. Other 4xx fail at
once. A reply must have a choice with non-empty string content; a refusal is reported as such,
and `finish_reason == "length"` is an error, because a cut-off answer can lose exactly the
citations this design depends on. The key is sent only as a header and masked if a server echoes
it in an error body. `ChatProviderError.status_code is None` means "no response at all", which the
CLI turns into exit code 2 with a one-line message.

Defaults: base URL `http://localhost:11434/v1` (Ollama), temperature 0, model unset. The model
name is required only when generation is used, so `ingest` and `evaluate` keep working without
generation settings.

### 3. Context: numbered passages, best-ranked prefix within a character budget

Retrieved hits are numbered by rank, `[1]` to `[n]`, each with its source (relative to the
corpus folder in the CLI, so absolute local paths are not sent to a hosted model) and the
document title when there is one. The budget counts every character of the rendered passages.
The first passage that does not fit is dropped with every lower-ranked one, rather than skipped
in favour of a shorter, lower-ranked passage: the model always sees the best-ranked evidence,
numbers have no gaps, and the rule is easy to state. Dropped passages are returned in the
answer. The budget is in characters, not tokens, because no tokenizer is a dependency and
characters are what the offsets use; it must be set conservatively for small context windows.
If no passage fits (no hits, or a budget smaller than the first passage) the model is not
called and the answer is the insufficient-context reply, with `model_called = false`.

### 4. Prompt: answer only from the passages, cite with `[n]`, or decline

The system message tells the model to use only the passages, to cite the supporting passage
after each sentence with its number in brackets, to cite only numbers that exist, and to reply
exactly "I don't know based on the provided context." when the passages are not enough. A
fixed sentence makes a declined answer detectable (`declined`); case, a typographic apostrophe
and the final period are ignored when matching.

### 5. Citations are parsed and checked, never trusted

`[2]`, `[2][3]` and `[2, 3]` are recognised. Each valid number maps to its passage's chunk:
document id, source, chunk id and the chunk's `start`/`end`, so
`document.text[start:end] == chunk.text` holds for every citation. Numbers that name no passage
(0, above `n`, or a passage dropped by the budget) are listed in `invalid_markers` instead of
being dropped. An answer that is not declined and has no valid citation is flagged `uncited`.
Citations point at whole chunks; finer spans would need the model to quote, which is not asked
for yet. Whether the cited passage actually supports the sentence is not checked here; that is
answer evaluation (groundedness), a later step.

### 6. A scripted test double, labelled as such

`ScriptedChatModel` replays canned replies in order, records the messages it received and fails
when it runs out. It is in the package (not only in tests) so the README example runs without a
server, and its name, docstring and default `model_name` (`scripted-test-double`) say that it is
not a language model. The CLI does not offer it: `ask` output always comes from a real server.

## Consequences

- The whole path (ingest, chunk, BM25 or hybrid retrieval, context, prompt, citation mapping) is
  tested over the Driftwood corpus without a network; the HTTP client is tested only with
  `httpx.MockTransport`. No answer from a real model has been produced in this repository yet,
  so prompt wording and citation compliance are unmeasured.
- `ask` uses BM25 by default: it is the best recorded retriever on Driftwood, and the only
  embedder available here is the non-semantic hashing baseline.
- Character budgets over- or under-fill token windows depending on the language and tokenizer.
- Answer quality metrics (groundedness, relevance, citation precision) remain to be built; the
  `Answer` record (citations, invalid markers, used and dropped context) is what they will read.
