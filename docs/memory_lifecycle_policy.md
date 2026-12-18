# Memory Lifecycle Policy

## Purpose and scope

This document distinguishes current Codebase Investigator behavior from the approved proposal. SQLite remains the initial store. Do not add a vector database or orchestration framework. Do not implement cross-session user memory until authenticated, server-verified user identity exists.

## 1. Current implementation status

| Area | Current behavior | Policy decision |
| --- | --- | --- |
| Conversation storage | `conversation_turns` and `conversation_messages` store explicit turn identity. `begin_conversation_turn()` atomically stores a PENDING turn and user message; `complete_conversation_turn()` stores the assistant message and completes it atomically. Legacy messages remain unlinked. | Preserve the complete transcript until session end or expiry. Add one derived summary row per session; do not replace transcript messages. |
| Turn identity and execution | Each turn has a UUID, sequence, status and five-minute lease fields. `begin_conversation_turn()`, `complete_conversation_turn()` and `fail_conversation_turn()` implement the turn lifecycle and expired-lease recovery. | Keep the current turn lifecycle. Summary generation may use only COMPLETED turns and must not change the outcome of an already completed investigation. |
| History retrieval | `get_recent_conversation_messages()` returns up to `CONVERSATION_HISTORY_TURN_LIMIT` (default 10) complete turns with COMPLETED status, ordered by sequence. The agent selects a contiguous suffix within `CONVERSATION_HISTORY_TOKEN_BUDGET` (default 4,000). There is no four-turn prompt cap or summary yet. | Keep 10 as the SQLite candidate retrieval cap. Send a valid older summary plus at most the latest four complete turns, subject to the shared historical token budget. |
| Gemini context | Historical messages become Gemini `user`/`model` contents. The current question is appended separately as a user content containing the repository path and question. | Proposed: prepend a clearly labeled valid summary, then up to four complete raw turns, then append the current question once. Summary and raw history share the existing 4,000-token budget, which does not cap the whole Gemini request. |
| Summaries/findings | No summaries, answer notes, or durable investigation findings are stored. Tool results live in the current `AgentExecutionState`; `ExecutionMemory` caches successful tool results only for one investigation. | Proposed: add one active, session-scoped summary capped at a 500-token target, plus session/repository-scoped evidence-backed findings. Defer answer notes and cross-session user memory. |
| Session lifecycle | Sessions are created `ACTIVE`; `ENDED` and `EXPIRED` enum values exist, but there is no end operation, inactivity timestamp, expiry worker, or memory cleanup. | Add a configurable 24-hour inactivity timeout and hard-delete session-specific memory on end/expiry. Keep failed/incomplete turns identifiable until cleanup. |
| Repository lifecycle | Repositories are cloned/reused at a shared owner/repository path. No clone cleanup or cross-process reference tracking exists. | Defer clone deletion until safe cross-process reference tracking exists. |
| Privacy | The WebSocket logs question length and session/turn metadata; it does not log full question or answer text. Transcript secret filtering is not implemented. | Keep content out of operational logs and apply the finalized high-confidence secret redaction before transcript or summary persistence. |
| Identity | Session UUIDs exist; authentication and user ownership do not. | Keep memory session-scoped. Do not treat a session UUID, GitHub URL, or repository owner as an authenticated user ID. |

Relevant code: `app/storage/session_store.py`, `app/main.py`, `app/agents/investigation_agent.py`, `app/agents/execution_state.py`, `app/agents/execution_memory.py`, `app/config.py`, and `app/tools/repository_tools.py`.

The schema and WebSocket turn lifecycle are implemented; summary and findings storage are not. The repository tools currently cap large outputs: `read_file` at 500 content lines or 30,000 characters, `search_code` at 100 matches and 500 characters per snippet, and `get_file_structure` at 500 paths. These caps do not change the memory lifecycle.

## 2. Proposed SQLite responsibilities

SQLite is the source of truth. Keep the transcript separate from derived memory.

### Sessions and turns

- Keep `sessions` as the session lifecycle record. Add UTC `last_activity_at` and `expires_at` when session expiry is implemented. The existing per-session pending-turn constraint and turn lease provide the concurrency record; do not duplicate that state in `sessions`.
- Add `conversation_turns`: `turn_id` (UUID primary key), `session_id` (foreign key), per-session `turn_sequence`, status (`PENDING`, `COMPLETED`, `FAILED`, `TIMED_OUT`), and created/completed timestamps. Enforce uniqueness of `(session_id, turn_sequence)`.
- Add `turn_id` to `conversation_messages` as a foreign key. Keep each full user question and successful assistant answer in this table; the turn row owns status and ordering. A failed or interrupted turn retains its user message and status until session cleanup.
- On acceptance, acquire the per-session investigation lock and insert the PENDING turn plus user message in one short transaction. If another investigation is active, reject the new question as not accepted using the existing WebSocket error envelope; do not create a second PENDING turn.
- On success, insert the assistant message and transition the turn to COMPLETED in one transaction. On a handled failure or timeout, transition it to FAILED or TIMED_OUT. A process crash may leave PENDING; recovery must identify stale leases and terminalize the turn before releasing the lock.

Do not hold a SQLite transaction during Gemini or tool execution. Use a compare-and-set/unique lock operation in a short transaction to prevent concurrent investigations across application workers, not only an in-process mutex. Use a random UUID lease-owner token per turn rather than a process ID, with a proposed five-minute lease. The lease exceeds the current 120-second overall investigation timeout and 60-second Gemini request timeout with margin. Before starting another tool/model operation and before committing a result, verify that the lease-owner token is still current. A worker that lost its lease cannot commit a late answer. Recover expired leases on the next question or a periodic recovery pass by conditionally marking the matching PENDING turn TIMED_OUT and releasing that lease. Do not use a heartbeat initially. This is intentionally simple; the trade-off is that an unusually delayed worker may lose its lease and its late result will be discarded. Configure SDK/request timeouts and test the lease interval against real worst-case execution time before rollout.

### Summary and findings

- Add one `conversation_summaries` row per session, not summary-version history. Store summary text, `last_covered_turn_id`, its sequence, and update time. The coverage boundary must refer to a COMPLETED turn.
- Keep the summary concise with a maximum target of 500 tokens. Validate its token count with the configured Gemini model; reject an over-budget replacement rather than truncating it mid-content.
- Refresh after a successful turn when older COMPLETED turns fall outside the latest-four raw-turn window. Build the replacement from the prior summary plus newly eligible COMPLETED turns, stopping at the last completed turn before the raw window.
- Exclude PENDING, FAILED and TIMED_OUT turns from both summary input and output. Treat repository conclusions as historical context and revalidate them through repository tools before relying on them as current facts.
- Generate and validate the replacement outside a SQLite transaction. Replace the active row atomically only when the candidate covers a later completed-turn sequence; a stale writer must not overwrite a newer summary. If generation or persistence fails, preserve the previous valid summary and the transcript.
- Before retrieval, verify that the summary's turn ID and sequence still identify a COMPLETED turn in this session, that its coverage ends before the raw window, and that it covers the older completed turns through that boundary. If stale or overlapping, exclude it and use eligible raw history instead.
- Apply the approved transcript secret-redaction policy to summary inputs and redact the generated summary before persistence. Transcript secret filtering is currently not implemented. Keep all transcript messages until session end/expiry.
- Add `session_findings` with `finding_id`, `session_id`, canonical repository key, claim/type, source `turn_id`, source tool/evidence reference, optional file path and line range, evidence fingerprint/excerpt, status, timestamps, and optional `supersedes_finding_id`/conflict group. Enforce retrieval scope on both session ID and canonical repository key.
- Defer a separate answer-notes table initially. If later needed, first show that summaries and findings do not cover the retrieval use case.
- **Foreign keys and deletion:** `conversation_turns.session_id` references `sessions.session_id` with `ON DELETE CASCADE`; unique `(session_id, turn_id)` supports same-session composite references. `conversation_messages` references `(session_id, turn_id)` in `conversation_turns` with `ON DELETE CASCADE` and enforces at most one message per `(turn_id, role)`. `conversation_summaries.session_id` is both its primary key and a cascading session foreign key; its `(session_id, last_covered_turn_id)` references a turn from that same session. `session_findings.session_id` cascades from sessions, and its source-turn reference is session-scoped. These cascades apply only when a session row is physically deleted; normal end/expiry keeps the session row as a tombstone and explicitly deletes findings, summary, messages, and turns in one transaction. Repository directories are not SQLite children and must never be removed by a cascade.
- Prefer one cleanup transaction that marks the session ENDED/EXPIRED and deletes its child memory atomically. If data volume forces batched cleanup, first make the session unavailable for reads and record cleanup-pending state; retry until all child rows are deleted. Do not expose partially cleaned memory.
- Keep Gemini calls outside SQLite transactions. Use short transactions for lease acquisition, turn creation/completion/failure, summary replacement, finding updates, and cleanup. A successful answer and COMPLETED state must commit together; a failure status and lease release must also commit together.

## 3. Lifecycle flow

The diagram shows the approved target flow. Turn creation, turn completion/failure, WebSocket integration, and investigation offloading are implemented. Summary generation/retrieval, findings, activity refresh, and expiry cleanup remain proposed.

```mermaid
flowchart TD
    Q[Validate active session and question] --> L[Acquire per-session investigation lease]
    L -->|Busy| X[Reject; question not accepted]
    L -->|Acquired| U[Atomically create PENDING turn and user message]
    U --> R[Retrieve up to 10 completed turns, summary, scoped findings]
    R --> B[Use valid older summary and select up to four newest complete turns within historical token budget]
    B --> I[Run Gemini with current question appended once]
    I -->|Success| A[Atomically save answer and mark COMPLETED]
    A --> D[Proposed: update summary when a completed turn falls outside latest four; persist evidence-backed findings]
    I -->|Failure/timeout| F[Mark turn FAILED/TIMED_OUT; no answer or derived memory]
    D --> T[Refresh activity]
    F --> T
    T --> Z[Release per-session lease]
    Z --> C[End/expiry cleanup hard-deletes session memory]
```

## 4. Write policy

### Transcript and turn status

- Every accepted question gets a new UUID `turn_id`, monotonically increasing per-session sequence, PENDING status, and a user message. Insert these atomically after acquiring the session lease.
- A completed investigation stores the assistant answer and marks its turn COMPLETED atomically. FAILED and TIMED_OUT turns remain identifiable with their user question and status, but have no assistant answer.
- Crashed PENDING turns are not treated as completed. A recovery path marks them failed/timed out once the owning investigation lease is safely stale.
- Normal conversation-history retrieval and summaries include only COMPLETED turns. Failed, timed-out, and PENDING turns remain available for operational inspection until session end/expiry, but are never presented as answered conversation context.
- Preserve every transcript message while the session is retained. Summaries do not replace or delete messages.

### Summary

- Maintain one active summary per session; do not retain summary versions. The summary has a maximum target of 500 tokens and stores `last_covered_turn_id`, `last_covered_turn_sequence`, and `updated_at`. Its coverage turn must belong to the same session and be COMPLETED.
- Refresh after a successful turn when older COMPLETED turns fall outside the latest-four raw-turn window. Build a replacement from the prior summary plus newly eligible COMPLETED turns. With no prior summary, summarize only the older completed prefix before the raw window.
- The summary must cover only older completed turns. Its coverage boundary must precede the first selected raw turn and must not overlap the raw history window. If a prior summary is stale, its coverage cannot be validated, or it overlaps raw history, exclude it from the request and use eligible raw turns instead.
- Failed, pending and timed-out turns never enter the summary. Treat repository conclusions as historical context rather than verified current facts; revalidate them through repository tools. Do not put raw tool dumps or unsupported claims in the summary.
- Generate and validate a candidate outside SQLite transactions. Count it with the configured Gemini model and reject a candidate over the 500-token target rather than character-truncating it. Replace the active row in a short transaction only if its `last_covered_turn_sequence` is later than the stored summary's boundary. A stale concurrent update must not overwrite a newer summary.
- If generation, validation or persistence fails, preserve the previous valid summary and the complete transcript. Summary failure does not turn a successful investigation into a failed response. Apply the existing high-confidence secret-redaction policy before persistence.

### Findings and evidence interface

- Persist a finding only when its claim is supported by a successful repository-tool result from that investigation. The assistant answer alone is not source evidence.
- A failed tool call disqualifies findings that rely on that call or its missing output; it must not suppress findings independently supported by successful tool calls. Validation errors and cached successful results must have explicit provenance and success state.
- The current agent returns only an answer string and does not expose structured tool evidence to the caller. Add a structured agent result (for example, `InvestigationResult(answer, tool_evidence, status)`) or a narrowly scoped evidence callback. Each evidence item should include tool/call identity, success or failure, relevant arguments, bounded result, and source references where available. Preserve the existing WebSocket response shape by returning only `answer` to the client.
- Store concise claims, not raw tool dumps or whole files. Record source `turn_id`, tool evidence reference, canonical repository key, paths/line ranges, and a short excerpt or fingerprint. Do not store credentials, tokens, passwords, private keys, unrelated personal data, or unsupported guesses in derived memory.
- **Transcript secret filtering default:** Before persistence, redact only high-confidence credential patterns: private-key blocks, recognizable provider/API access tokens, and values assigned to names such as `password`, `token`, `api_key`, or `client_secret`. Replace the detected value with `[REDACTED]` while retaining the rest of the message, role, turn, and timestamp. Do not add a general-purpose PII detector or reject an otherwise valid question. This protects stored transcript and derived memory but does not sanitize the live question before it is sent to Gemini; do not claim that persistence filtering prevents external transmission. False positives can hide literal examples, and pattern matching can miss unknown secret formats, so keep patterns narrow and test representative values.

## 5. Retrieval policy

### Conversation

- SQLite retains the existing maximum retrieval cap of 10 COMPLETED turns, ordered by per-session sequence. PENDING, FAILED and TIMED_OUT turns do not count toward this cap. This cap is distinct from the maximum of four raw turns sent to Gemini. Summary catch-up reads newly eligible completed turns after the stored summary boundary from SQLite; a delayed summary update must not silently skip turns just because they are outside the Gemini prompt window.
- Send at most the latest four eligible complete turns. Four is a maximum, not a guaranteed count. If the token budget cannot fit four whole turns, select the newest contiguous suffix that fits; never split a turn. If the newest turn itself cannot fit, do not include older disconnected turns.
- Retrieve the one active summary only when its coverage is valid, ends before the selected raw-turn window, and does not overlap that window. The summary covers older completed conversation only. If it is stale or overlaps, exclude it and use eligible raw history.
- Place a clearly labeled summary before the chronological raw turns. Append the current user question separately and exactly once as the final Gemini user content. The current PENDING turn is excluded from summary and historical retrieval.

### Findings

- Filter by exact `session_id` and canonical repository key. Do not share findings across sessions, even for the same public repository.
- Rank candidates with SQLite-compatible signals: question/path/symbol keyword overlap, finding type, verification state, and recency. Exclude expired, superseded, stale, or unresolved-conflict findings unless explicitly included as a labeled conflict.
- Deduplicate using a deterministic fingerprint over normalized repository key, claim/type, and path/symbol. A fingerprint identifies candidates, not truth.
- Refresh an unchanged finding’s verification time only after new successful evidence confirms it. Changed claims create a replacement linked with `supersedes_finding_id`. Incompatible supported claims remain a labeled unresolved conflict until revalidated; do not silently choose based only on recency.
- Revalidate stored file paths and evidence before treating a finding as current. If content changed or the path disappeared, mark it stale and exclude it from normal retrieval.

### Token limits

- **Implemented today:** `CONVERSATION_HISTORY_TURN_LIMIT=10` caps completed turns returned from SQLite and `CONVERSATION_HISTORY_TOKEN_BUDGET=4000` bounds historical conversation content. The current agent counts candidate historical `Content` objects with `client.models.count_tokens()`; there is no summary content or four-turn prompt cap yet. This count excludes the current question, system instruction and tool declarations, so 4,000 is not a cap for the complete Gemini request.
- **Proposed hybrid selection:** Treat four raw turns as a maximum. Count the valid summary plus each candidate complete turn together against the same 4,000-token historical budget. The summary's 500-token target is part of, not additional to, that 4,000-token budget. Preserve chronological ordering and the newest contiguous suffix; include fewer than four turns when required by the budget.
- If the summary plus raw turns cannot fit, keep the valid summary and add the newest whole turns that fit in the remaining budget. If the summary is invalid or stale, omit it and select raw turns within the full history budget. Never split a turn or send the current question twice.
- Preserve the current safe token-count failure behavior: log the failure and retain only a recent suffix already confirmed within budget; if no candidate was successfully counted, send no historical messages. Do not silently assume failed counting means zero tokens.
- The existing 4,000-token budget applies only to the summary and raw historical conversation content. It does not count the current question, system instruction, tool declarations, findings or tool results, and is not a cap for the complete Gemini request.
- Add a proposed `INVESTIGATION_FINDINGS_TOKEN_BUDGET=1000`. If more findings match, include the highest-ranked whole findings that fit. If finding token counting fails, omit findings for that request.
- Add a proposed `GEMINI_INPUT_TOKEN_BUDGET=32000` as the app-level ceiling for each complete Gemini input: `state.contents` including current question and accumulated tool exchanges, plus system instruction and tool declarations. Also reserve 4,000 tokens for model output/thinking and set the generation output cap accordingly. At configuration/rollout, use the lower of this app ceiling and the configured model's documented input limit minus that reserve; do not assume every configured model has the same limit.
- Before each Gemini generation round, count the complete candidate request with the same system instruction and tools. If it is over budget, remove optional findings first, then the older summary, then the oldest complete historical turns while preserving the newest contiguous suffix and current question. Do not drop the active tool-call/result exchange to force a fit. If mandatory current contents still exceed budget, return a clear context-limit error. If whole-request counting fails, omit findings and all historical conversation and fail closed rather than send an unverified over-budget request. This full-request counter fallback is separate from the existing history-only fallback: on history counting failure, the agent logs the error and sends no historical messages.
- These limits add counting calls and may reject an investigation after unusually large accumulated tool exchanges. They bound memory and prompt growth without adding another service; the model-specific effective limit and output reserve must be checked when changing `GEMINI_MODEL`.

## 6. Update policy

- **Duplicate findings:** Use a deterministic normalized fingerprint to locate likely duplicates, including canonical repository, claim/type, and path/symbol. Verify evidence before treating them as identical.
- **Unchanged finding:** Refresh `last_verified_at` and expiry only when successful tool evidence confirms the same claim and evidence fingerprint. Preserve the finding ID and append source provenance.
- **Changed finding:** Insert a replacement and link the old finding through `supersedes_finding_id`; do not silently overwrite its evidence.
- **Conflicting evidence:** Keep incompatible supported claims labeled in one conflict group with their source turns/evidence. Do not resolve by recency alone. Revalidate against the checkout; leave the group unresolved when evidence remains inconclusive.
- **Paths and line ranges:** Re-read the path/range before relying on stored references. Missing paths or changed fingerprints mark the finding stale. Line numbers are hints, not stable identity.
- **Summary:** Replace the single active summary only after generating and validating a summary through a specific completed-turn sequence. Commit the replacement in one short transaction; no summary-version retention is required initially.

## 7. Expiry policy

- Add a configurable inactivity timeout defaulting to **24 hours**. Store UTC `last_activity_at`/`expires_at` on the session.
- Refresh inactivity on accepted questions and completed investigations, not ordinary session reads. A question accepted but never completed still refreshes at acceptance; completion refreshes again. Background clone completion does not refresh activity.
- Keep FAILED, TIMED_OUT, and stale PENDING turns identifiable until end/expiry cleanup. A failed turn is not deleted merely because its investigation failed.
- On explicit end or inactivity expiry, mark the session ENDED/EXPIRED and hard-delete session-specific transcript messages, turns, summary, findings, and any run data in an idempotent cleanup transaction (or bounded batches if needed). Retain only the minimal seven-day tombstone defined below. Do not restore an ended/expired session when cleanup fails; retry cleanup.
- **Tombstone retention default:** After deleting child memory, retain only the session UUID, terminal status, and terminal/cleanup timestamps for seven days, then delete the session row. Scrub repository URL and local repository path from the tombstone. This short window supports idempotent retries and lets clients distinguish a recently ended/expired session from an unknown ID; after seven days the API may return not found. The tombstone is not conversation memory and conveys no authenticated ownership.
- Check expiry on question acceptance and with a periodic cleanup worker so abandoned sessions expire without reconnect. Ordinary session reads do not extend the timeout.
- **Repository clone deletion is deferred.** Clones are shared by canonical repository path. Do not delete them on session end/expiry until safe cross-process reference tracking exists, including in-progress clones/investigations, acquisition/deletion races, and path validation under the configured repository root.

### Future user memory

Do not persist or retrieve cross-session user memory until authentication provides a stable, server-verified owner ID. If later added, use separate tables and explicit retention, access, export, and deletion rules; the session’s 24-hour timeout does not apply to user memory.

## 8. Privacy and failure handling

- The current WebSocket logs metadata and does not log full question or answer values. Preserve that behavior. Before persisting transcript or summary content, apply the approved high-confidence secret-redaction policy; avoid logging memory contents and redact secrets from errors.
- If turn creation fails, do not start Gemini. If answering fails, atomically mark the accepted turn FAILED/TIMED_OUT and release the session lease. If answer persistence fails, do not report a durable completed turn; keep retry/idempotency keyed by `turn_id`.
- Summary/finding extraction or persistence failure must not change a successful investigation into a failed user response. Preserve the completed turn, keep the prior summary, log metadata-only failure, and retry derivation later.
- Retrieval failure should fall back to bounded recent completed turns without crossing session/repository scope. If token counting fails, use the defined safe fallback above.
- SQLite transactions remain short. Use uniqueness constraints and stable turn/source IDs for idempotency. Test busy/IO errors and transaction rollback. Never hold a write lock while calling Gemini or deleting repository files.
- When enforcing same-session concurrency, reject or queue consistently. The initial policy is reject a new question while a non-stale turn lease is held. Recover a lease only after confirming its owner cannot still be running; stale-turn timeout must be compatible with the existing 120-second investigation timeout and 60-second Gemini request timeout.

## 9. Implementation sequence

1. **Implemented:** Add the versioned SQLite turn schema and migration. Preserve unlinked legacy messages.
2. **Implemented:** Add atomic turn acceptance, completion and failure/timeout storage functions, including the five-minute per-turn lease and expired-turn recovery on a later acceptance.
3. **Implemented:** Integrate the lifecycle into the WebSocket flow. Run synchronous investigation work with `asyncio.to_thread()`, save completion before sending the response, preserve the response format, and keep full question/answer text out of operational logs.
4. **Proposed:** Implement high-confidence transcript secret filtering for memory inputs before summary generation and redact generated summaries before persistence.
5. **Proposed:** Add one active summary row per session with the coverage boundary. Generate a concise summary after a successful turn causes older completed turns to fall outside the latest-four raw-turn window. Replace it atomically and monotonically; preserve the prior summary and transcript on failure.
6. **Proposed:** Change Gemini history selection to a maximum of four recent complete turns, select a newest contiguous suffix with a valid summary under the shared 4,000-token budget, and append the current question once. Retain the 10-turn SQLite retrieval cap and current safe token-count failure behavior.
7. **Proposed:** Add a structured evidence interface from the agent, then session/repository-scoped findings with evidence qualification, deduplication, supersession, conflicts, and path revalidation. Defer answer notes.
8. **Proposed:** Add 24-hour activity refresh and hard-delete cleanup for session-specific data. Keep repository clone deletion disabled until cross-process reference tracking is designed and tested.
9. **Later:** Roll out with metadata-only metrics for accepted/completed/failed turns, memory selection/token counts, summary refresh failures and coverage lag, finding derivation failures, stale findings, expiry, and cleanup retries.

## 10. Testing requirements

- Verify accepted turn and user message are atomic; assistant answer and COMPLETED transition are atomic; failure/timeout states retain the question and are excluded from history and summaries.
- Verify duplicate/retried turn operations are idempotent and a crash-left PENDING turn is recovered without concurrent execution.
- Verify concurrent WebSocket questions in one session cannot both investigate; distinct sessions remain independent.
- Verify storage returns at most 10 completed turns in sequence order; Gemini context contains at most the latest four eligible complete turns and chooses a newest contiguous suffix under budget. Include fewer-than-four history, oversized newest turn, incomplete/failed turns, count failure, and current-question-once cases.
- Verify a valid summary precedes raw history, covers only older completed turns, and does not overlap the latest-four raw window. Test that stale, invalid or overlapping summaries are excluded.
- Verify summary refresh begins when completed turns fall outside the latest-four window, combines the prior summary with newly eligible completed turns, stays within its 500-token target, and updates its turn ID/sequence boundary.
- Verify failed/pending/timed-out turns never enter summaries; summary generation/persistence failure preserves the prior active summary and all transcript rows; a monotonic update prevents an older concurrent result from overwriting a newer summary.
- Verify the summary and raw turns share the 4,000-token history budget, while the current question is appended separately exactly once.
- Verify findings require successful evidence, tool-level failure does not disqualify unrelated successful evidence, and scope, deduplication, refresh, supersession, conflict, and stale-path behavior are correct.
- Verify activity refresh occurs on acceptance and completion but not reads; 24-hour expiry and explicit end hard-delete session memory idempotently while retaining failed-turn identity until cleanup.
- Verify cleanup does not delete shared repositories; keep repository deletion tests deferred until cross-process reference tracking exists.
- Verify logs contain no full question, answer, summary, finding, or secret values.

## Finalized decisions for the four former open items

### Transcript secret filtering

- **Problem:** Raw conversation text can contain credentials, and this application persists the transcript.
- **Recommendation:** Redact high-confidence secret patterns before persistence using the narrow patterns described above. Keep message/turn structure and replace only detected values. Remove full question/answer content from operational logs. This protects stored data while keeping ordinary question text intact.
- **Risk/trade-off:** Pattern matching can miss unfamiliar secrets or mask literal examples. It does not sanitize the live prompt sent to Gemini; that is a separate policy decision.

### Session lease ownership and crash recovery

- **Problem:** Concurrent requests or a crashed worker can leave two investigations running for one session or leave a turn stuck PENDING.
- **Recommendation:** Use a random per-turn UUID lease owner in SQLite, acquired with a short conditional transaction. Set a five-minute lease, recover an expired PENDING turn as TIMED_OUT, and require the owner token for subsequent tool/model work and state commits. Do not add heartbeat renewal initially.
- **Risk/trade-off:** A worker delayed beyond the lease can lose its result; owner checks prevent it from committing after recovery. Five minutes is a proposed margin over current request/investigation timeouts and must be validated before rollout.

### Session tombstone retention

- **Problem:** Deleting all session rows immediately makes retries and recently ended-session status indistinguishable from an unknown session, while retaining full session metadata creates unnecessary exposure.
- **Recommendation:** Delete child conversation and memory data immediately on end/expiry. Retain only session UUID, terminal status, and terminal/cleanup timestamps for seven days, scrub repository URL/path, then delete the session row.
- **Risk/trade-off:** A client can query terminal status only during the seven-day window; afterward the API returns not found. The tombstone provides lifecycle bookkeeping, not authenticated ownership.

### Findings and complete Gemini context budgets

- **Problem:** The current 4,000-token limit covers historical conversation contents only; it cannot bound findings, tool results, system instructions, or the current request as it grows across tool rounds.
- **Recommendation:** Share the existing 4,000-token historical-content budget between a summary with a maximum 500-token target and up to four raw complete turns; the current question remains separate. Cap findings at 1,000 tokens, and cap each complete Gemini input at 32,000 tokens, or the configured model's input limit minus a 4,000-token output/thinking reserve, whichever is lower. Count the complete request before every generation. On overflow, remove findings, then summary, then oldest complete historical turns. If mandatory current/tool contents still exceed the cap, return a context-limit error. If full-request counting fails, omit optional memory and fail closed rather than sending an unverified request.
- **Risk/trade-off:** Whole-request counting adds latency and a transient counter failure can make an investigation unavailable. The 32,000-token app cap is a conservative operational ceiling, not a claim about every model; validate it when changing `GEMINI_MODEL`.
