# Memory Lifecycle Policy

## Purpose and scope

This document distinguishes current Codebase Investigator behavior from the approved proposal. SQLite remains the initial store. Do not add a vector database or orchestration framework. Do not implement cross-session user memory until authenticated, server-verified user identity exists.

## 1. Current implementation status

| Area | Current behavior | Policy decision |
| --- | --- | --- |
| Conversation storage | `conversation_messages` stores `user` and `assistant` content with a session foreign key and timestamps. The WebSocket saves both messages after a successful investigation, in separate storage calls. | Add explicit turns and transactional state transitions. Preserve the complete transcript until session end or expiry. |
| Turn identity | Turns are inferred from chronological role order; there is no `turn_id`. | Each accepted question receives a unique `turn_id` and status. Prevent concurrent investigations for one session. |
| History retrieval | `get_recent_conversation_messages()` returns up to `CONVERSATION_HISTORY_TURN_LIMIT` complete turns (default 10). The agent selects a contiguous suffix within `CONVERSATION_HISTORY_TOKEN_BUDGET` (default 4,000). | Keep the 10-turn storage cap. Prioritize the newest five complete turns; if they exceed budget, select the newest contiguous suffix that fits. |
| Gemini context | Historical messages become Gemini `user`/`model` contents. The current question is appended separately as a user content containing the repository path and question. | Keep history selection separate from the current question. The existing 4,000-token budget counts only historical conversation contents, not the whole Gemini request. |
| Summaries/findings | No summaries, answer notes, or durable investigation findings are stored. Tool results live in the current `AgentExecutionState`; `ExecutionMemory` caches successful tool results only for one investigation. | Add one active summary and session/repository-scoped, evidence-backed findings. Defer answer notes. |
| Session lifecycle | Sessions are created `ACTIVE`; `ENDED` and `EXPIRED` enum values exist, but there is no end operation, inactivity timestamp, expiry worker, or memory cleanup. | Add a configurable 24-hour inactivity timeout and hard-delete session-specific memory on end/expiry. Keep failed/incomplete turns identifiable until cleanup. |
| Repository lifecycle | Repositories are cloned/reused at a shared owner/repository path. No clone cleanup or cross-process reference tracking exists. | Defer clone deletion until safe cross-process reference tracking exists. |
| Privacy | `main.py` logs full question and answer text (`question=%r`, `answer=%r`). | Remove full-content logging; use session/turn IDs, lengths, counts, request IDs, and timings instead. |
| Identity | Session UUIDs exist; authentication and user ownership do not. | Keep memory session-scoped. Do not treat a session UUID, GitHub URL, or repository owner as an authenticated user ID. |

Relevant code: `app/storage/session_store.py`, `app/main.py`, `app/agents/investigation_agent.py`, `app/agents/execution_state.py`, `app/agents/execution_memory.py`, `app/config.py`, and `app/tools/repository_tools.py`.

The repository tools currently cap large outputs: `read_file` at 500 content lines or 30,000 characters, `search_code` at 100 matches and 500 characters per snippet, and `get_file_structure` at 500 paths. These caps do not change the memory lifecycle.

## 2. Proposed SQLite responsibilities

SQLite is the source of truth. Keep the transcript separate from derived memory.

### Sessions and turns

- Keep `sessions` as the session lifecycle record. Add UTC `last_activity_at`, `expires_at`, and an in-flight turn/lease field or equivalent concurrency record.
- Add `conversation_turns`: `turn_id` (UUID primary key), `session_id` (foreign key), per-session `turn_sequence`, status (`PENDING`, `COMPLETED`, `FAILED`, `TIMED_OUT`), and created/completed timestamps. Enforce uniqueness of `(session_id, turn_sequence)`.
- Add `turn_id` to `conversation_messages` as a foreign key. Keep each full user question and successful assistant answer in this table; the turn row owns status and ordering. A failed or interrupted turn retains its user message and status until session cleanup.
- On acceptance, acquire the per-session investigation lock and insert the PENDING turn plus user message in one short transaction. If another investigation is active, reject the new question as not accepted using the existing WebSocket error envelope; do not create a second PENDING turn.
- On success, insert the assistant message and transition the turn to COMPLETED in one transaction. On a handled failure or timeout, transition it to FAILED or TIMED_OUT. A process crash may leave PENDING; recovery must identify stale leases and terminalize the turn before releasing the lock.

Do not hold a SQLite transaction during Gemini or tool execution. Use a compare-and-set/unique lock operation in a short transaction to prevent concurrent investigations across application workers, not only an in-process mutex. The lease expiry must exceed the maximum investigation duration and must not allow a second run while the first can still be active. Recovery must be designed around worker crashes and the existing investigation timeout.

### Summary and findings

- Add one `conversation_summaries` row per session, not summary-version history. Store summary text, `last_covered_turn_id`, its sequence, and update time. The coverage boundary must refer to a COMPLETED turn.
- Replace the active summary transactionally only after a non-empty replacement has been generated and validated. Keep all transcript messages until session end/expiry.
- Add `session_findings` with `finding_id`, `session_id`, canonical repository key, claim/type, source `turn_id`, source tool/evidence reference, optional file path and line range, evidence fingerprint/excerpt, status, timestamps, and optional `supersedes_finding_id`/conflict group. Enforce retrieval scope on both session ID and canonical repository key.
- Defer a separate answer-notes table initially. If later needed, first show that summaries and findings do not cover the retrieval use case.
- Foreign keys should tie turns, messages, summaries, and findings to a session. Define explicit hard-delete behavior for children; repository directories are not SQLite children and must never be removed by a cascade.

## 3. Lifecycle flow

```mermaid
flowchart TD
    Q[Validate active session and question] --> L[Acquire per-session investigation lease]
    L -->|Busy| X[Reject; question not accepted]
    L -->|Acquired| U[Atomically create PENDING turn and user message]
    U --> R[Retrieve up to 10 completed turns, summary, scoped findings]
    R --> B[Prioritize newest five; apply historical token budget]
    B --> I[Run Gemini with current question appended once]
    I -->|Success| A[Atomically save answer and mark COMPLETED]
    A --> D[Update summary and persist evidence-backed findings]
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

- Maintain one active summary per session. Refresh after successful completion when completed turns fall outside the newest-five raw-turn window or a configured refresh threshold is reached.
- Summarize only a contiguous range of COMPLETED turns ending at `last_covered_turn_id`. Never advance coverage past a failed, pending, or timed-out turn as if it had an answer.
- Generate outside a database transaction. Validate output, then transactionally replace the row. If generation or persistence fails, keep the prior summary and transcript.

### Findings and evidence interface

- Persist a finding only when its claim is supported by a successful repository-tool result from that investigation. The assistant answer alone is not source evidence.
- A failed tool call disqualifies findings that rely on that call or its missing output; it must not suppress findings independently supported by successful tool calls. Validation errors and cached successful results must have explicit provenance and success state.
- The current agent returns only an answer string and does not expose structured tool evidence to the caller. Add a structured agent result (for example, `InvestigationResult(answer, tool_evidence, status)`) or a narrowly scoped evidence callback. Each evidence item should include tool/call identity, success or failure, relevant arguments, bounded result, and source references where available. Preserve the existing WebSocket response shape by returning only `answer` to the client.
- Store concise claims, not raw tool dumps or whole files. Record source `turn_id`, tool evidence reference, canonical repository key, paths/line ranges, and a short excerpt or fingerprint. Do not store credentials, tokens, passwords, private keys, unrelated personal data, or unsupported guesses in derived memory. Decide whether/how to detect secrets in transcript writes before claiming that raw transcript storage excludes them.

## 5. Retrieval policy

### Conversation

- Storage retrieves at most the existing 10 most recent COMPLETED turns, ordered by per-session sequence. PENDING, FAILED, and TIMED_OUT turns do not count toward this normal-history limit.
- Within those candidates, prioritize the newest five complete turns. If these turns exceed the token budget, choose the newest contiguous suffix that fits; never split a turn. Older retrieved turns may be included only if they are part of that same suffix and fit.
- Retrieve the one active summary only when its `last_covered_turn_sequence` is before the raw-turn window. The summary covers older completed conversation; do not retrieve overlapping or out-of-boundary content.
- The current user question is excluded from historical selection and appended exactly once as the existing final Gemini user content.

### Findings

- Filter by exact `session_id` and canonical repository key. Do not share findings across sessions, even for the same public repository.
- Rank candidates with SQLite-compatible signals: question/path/symbol keyword overlap, finding type, verification state, and recency. Exclude expired, superseded, stale, or unresolved-conflict findings unless explicitly included as a labeled conflict.
- Deduplicate using a deterministic fingerprint over normalized repository key, claim/type, and path/symbol. A fingerprint identifies candidates, not truth.
- Refresh an unchanged finding’s verification time only after new successful evidence confirms it. Changed claims create a replacement linked with `supersedes_finding_id`. Incompatible supported claims remain a labeled unresolved conflict until revalidated; do not silently choose based only on recency.
- Revalidate stored file paths and evidence before treating a finding as current. If content changed or the path disappeared, mark it stale and exclude it from normal retrieval.

### Token limits

- Keep `CONVERSATION_HISTORY_TURN_LIMIT=10` as the storage retrieval cap and `CONVERSATION_HISTORY_TOKEN_BUDGET=4000` as the existing historical-conversation-content budget. The current agent counts candidate historical `Content` objects with `client.models.count_tokens()`; it does not include the current question, system instruction, or tool declarations in that count. Therefore 4,000 is not a cap for the complete Gemini request.
- Preserve the current safe token-count failure behavior: log the failure and retain only a recent suffix already confirmed within budget; if no candidate was successfully counted, send no historical messages. Do not silently assume failed counting means zero tokens.
- The newest five turns have priority within the historical conversation budget. If they cannot fit, use the newest contiguous suffix that does. A future combined prompt still needs explicit headroom for system instructions, tools, current question, tool outputs, and generated output. Findings need a separately configured bound or an agreed total-context allocation before they are added to requests. Do not claim that the existing 4,000-token setting bounds either findings or the whole request.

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
- On explicit end or inactivity expiry, mark the session ENDED/EXPIRED and hard-delete session-specific transcript messages, turns, summary, findings, and any run data in an idempotent cleanup transaction (or bounded batches if needed). Keep the session row/status as a tombstone if required for API behavior and audit; define any tombstone retention separately. Do not restore an ended/expired session when cleanup fails; retry cleanup.
- Check expiry on question acceptance and with a periodic cleanup worker so abandoned sessions expire without reconnect. Ordinary session reads do not extend the timeout.
- **Repository clone deletion is deferred.** Clones are shared by canonical repository path. Do not delete them on session end/expiry until safe cross-process reference tracking exists, including in-progress clones/investigations, acquisition/deletion races, and path validation under the configured repository root.

### Future user memory

Do not persist or retrieve cross-session user memory until authentication provides a stable, server-verified owner ID. If later added, use separate tables and explicit retention, access, export, and deletion rules; the session’s 24-hour timeout does not apply to user memory.

## 8. Privacy and failure handling

- Remove full question and answer values from `main.py` logs. Keep operational metadata such as session/turn ID, content length, message count, request ID, status, and duration. Redact secrets from errors and avoid logging memory contents.
- If turn creation fails, do not start Gemini. If answering fails, atomically mark the accepted turn FAILED/TIMED_OUT and release the session lease. If answer persistence fails, do not report a durable completed turn; keep retry/idempotency keyed by `turn_id`.
- Summary/finding extraction or persistence failure must not change a successful investigation into a failed user response. Preserve the completed turn, keep the prior summary, log metadata-only failure, and retry derivation later.
- Retrieval failure should fall back to bounded recent completed turns without crossing session/repository scope. If token counting fails, use the defined safe fallback above.
- SQLite transactions remain short. Use uniqueness constraints and stable turn/source IDs for idempotency. Test busy/IO errors and transaction rollback. Never hold a write lock while calling Gemini or deleting repository files.
- When enforcing same-session concurrency, reject or queue consistently. The initial policy is reject a new question while a non-stale turn lease is held. Recover a lease only after confirming its owner cannot still be running; stale-turn timeout must be compatible with the existing 120-second investigation timeout and 60-second Gemini request timeout.

## 9. Implementation sequence

1. Remove full question/answer logging and define transcript secret handling, end semantics, and hard-delete/tombstone retention.
2. Add SQLite migration for turn IDs/sequences/status, message-to-turn relation, activity/expiry fields, and the single-summary/findings tables. Define foreign keys and deletion behavior.
3. Implement transaction APIs: accept turn + user message + session lease atomically; complete turn + assistant answer atomically; terminalize failure/timeout and release lease safely. Prevent same-session concurrency across workers and define stale lease recovery.
4. Update retrieval to return up to 10 completed turns by sequence; apply newest-five priority, contiguous token selection, and the existing count-failure fallback. Keep current question out of history.
5. Add one active summary with a completed-turn coverage boundary and transactional replacement. Keep transcript messages intact until session cleanup.
6. Add a structured evidence interface from the agent, then session/repository-scoped findings with evidence qualification, deduplication, supersession, conflicts, and path revalidation. Defer answer notes.
7. Add 24-hour activity refresh and hard-delete cleanup for session-specific data. Keep repository clone deletion disabled until cross-process reference tracking is designed and tested.
8. Roll out with metadata-only metrics for accepted/completed/failed turns, memory selection/token counts, derivation failures, stale findings, expiry, and cleanup retries.

## 10. Testing requirements

- Verify accepted turn and user message are atomic; assistant answer and COMPLETED transition are atomic; failure/timeout states retain the question and are excluded from history and summaries.
- Verify duplicate/retried turn operations are idempotent and a crash-left PENDING turn is recovered without concurrent execution.
- Verify concurrent WebSocket questions in one session cannot both investigate; distinct sessions remain independent.
- Verify storage returns at most 10 completed turns in sequence order; retrieval prioritizes newest five and chooses a newest contiguous suffix under budget. Include oversized newest turn, incomplete/failed turns, count failure, and current-question-once cases.
- Verify summary coverage ends at a completed turn, replacement is transactional, failure preserves the prior summary, and transcript rows remain until expiry.
- Verify findings require successful evidence, tool-level failure does not disqualify unrelated successful evidence, and scope, deduplication, refresh, supersession, conflict, and stale-path behavior are correct.
- Verify activity refresh occurs on acceptance and completion but not reads; 24-hour expiry and explicit end hard-delete session memory idempotently while retaining failed-turn identity until cleanup.
- Verify cleanup does not delete shared repositories; keep repository deletion tests deferred until cross-process reference tracking exists.
- Verify logs contain no full question, answer, summary, finding, or secret values.

## Remaining decisions before implementation

- Define secret detection/redaction behavior for transcript messages while preserving a complete sanitized transcript.
- Choose queue versus immediate WebSocket error semantics for a concurrent same-session question; this policy recommends rejection.
- Define lease owner identity, heartbeat/recovery behavior, and safe stale-lock interval around the 120-second investigation timeout.
- Choose transcript/tombstone retention after session hard deletion and the operational access policy for failed-turn details.
- Set a separate findings-context cap and reserve total Gemini request headroom; the existing 4,000-token historical conversation budget does not cover the full request.
