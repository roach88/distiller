# Data Integrity Review: Distiller

**Reviewer:** Claude Opus 4.6 (automated)
**Date:** 2026-04-10
**Scope:** File operations, SQLite usage, transaction safety, data consistency, PII handling, data flow correctness

---

## Executive Summary

The Distiller pipeline demonstrates solid architectural design with a clean stage-by-stage data flow, good use of SQLite constraints, and thoughtful PII redaction patterns. However, there are **critical data integrity risks** around missing transaction boundaries in the ingestion path (partial session writes on failure), a TOCTOU race in deduplication, incomplete PII pattern coverage, and silent data loss in the export stage. The intermediate files contain full unredacted data written to disk before cleanup, creating a PII exposure window.

---

## Findings

### CRITICAL

#### C1: No Transaction Wrapping Around Session + Turns Insert (Partial Write on Failure)

**File:** `/Users/tyler/Dev/tools/distiller/scripts/ingest.py`, lines 353-389
**Description:** `ingest_session_file()` calls `insert_session()` and then `insert_turns_and_tools()` as separate operations on the same connection, but there is no explicit transaction boundary wrapping both. If the process crashes or an exception occurs after the session row is inserted but before all turns are inserted, the database will contain a session with incomplete or zero turns. The outer `ingest_backfill()` only calls `conn.commit()` once at line 432 after processing ALL sessions, which means a crash mid-batch loses all uncommitted work for that entire run.

**Impact:** Database can end up with orphaned session rows (sessions with no turns), or an entire batch of work can be lost on crash. Re-running will skip those sessions because `session_exists()` returns True, so the orphaned sessions become permanently incomplete.

**Remediation:**
1. Wrap `insert_session()` + `insert_turns_and_tools()` in an explicit `BEGIN`/`COMMIT` per session using `with conn:` context manager or manual transaction control.
2. Add periodic commits (e.g., every N sessions) rather than one commit at the very end.
3. Consider `INSERT OR REPLACE` semantics or deleting the session before re-insert to allow recovery from partial writes.

---

#### C2: TOCTOU Race in Deduplication Check

**File:** `/Users/tyler/Dev/tools/distiller/scripts/ingest.py`, lines 231-265
**Description:** `session_exists()` checks for an existing session, then `insert_session()` inserts if absent. These are two separate queries with no locking. If two processes run ingestion concurrently (e.g., the cron job and a manual `distiller run`), both could pass the `session_exists()` check and attempt to insert the same session. The `sessions.id` is a PRIMARY KEY so the second insert would fail with a constraint violation, causing the entire batch to roll back (since there's only one commit at the end).

**Impact:** Concurrent runs can cause one run to fail entirely, losing all progress. The single-commit-at-end design amplifies this: one duplicate collision rolls back ALL sessions from that run.

**Remediation:**
1. Use `INSERT OR IGNORE INTO sessions` instead of check-then-insert.
2. Alternatively, use `BEGIN IMMEDIATE` transactions to acquire write locks.
3. Add per-session commits (see C1) so a single collision doesn't roll back the entire batch.

---

#### C3: TOCTOU Race in `log_turn()` Turn Number Assignment

**File:** `/Users/tyler/Dev/tools/distiller/scripts/log_event.py`, lines 104-141
**Description:** `log_turn()` reads the current max turn_number, increments it, then inserts. This is a classic race condition under concurrent access. Two concurrent `log_turn()` calls for the same session could both read the same max, compute the same next turn_number, and one will fail due to the `UNIQUE(session_id, turn_number)` constraint. Each call also opens and closes its own connection (via `get_connection()`), so there is no connection-level serialization.

**Impact:** Under concurrent hook invocations (which Claude Code can trigger), turn logging can fail with unique constraint violations, losing event data.

**Remediation:**
1. Use `INSERT INTO turns ... SELECT COALESCE(MAX(turn_number), 0) + 1 FROM turns WHERE session_id = ?` as a single atomic statement.
2. Alternatively, use `BEGIN IMMEDIATE` to serialize writes.

---

### HIGH

#### H1: Intermediate Files Contain Unredacted PII on Disk

**File:** `/Users/tyler/Dev/tools/distiller/pipeline.py`, lines 93-98 and 228-232
**Description:** The pipeline writes `sessions.json` and `conversations.json` to disk BEFORE PII redaction occurs. These files contain raw conversation content including any PII, secrets, or API keys. While the pipeline deletes `conversations.json`, `cleaned.json`, and `scored.json` at line 229, it does NOT delete `sessions.json` (the raw export from the database).

**Impact:** Raw unredacted data sits on disk during pipeline execution. `sessions.json` is never cleaned up and persists after the run, containing all raw conversation content with PII. Even for the intermediate files that are deleted, a crash mid-pipeline leaves them on disk permanently.

**Remediation:**
1. Add `sessions_path` to the cleanup list at line 229.
2. Consider using `tempfile.NamedTemporaryFile` for intermediate files so they're cleaned up even on crash.
3. Alternatively, use in-memory pipeline stages to avoid writing unredacted data to disk at all.

---

#### H2: `decode_project_path()` Incorrectly Decodes Paths with Hyphens

**File:** `/Users/tyler/Dev/tools/distiller/scripts/ingest.py`, lines 58-69
**Description:** The function replaces ALL hyphens with forward slashes: `-Users-tyler-my-cool-project` becomes `/Users/tyler/my/cool/project` instead of `/Users/tyler/my-cool-project`. Claude Code's actual encoding uses a different scheme that preserves literal hyphens in directory names.

**Impact:** Project paths and project names are incorrectly decoded, which means:
- `project_name` stored in the database is wrong (e.g., "project" instead of "my-cool-project")
- The `--project` filter may not match expected names
- Session metadata in the database is inaccurate

**Remediation:** Investigate Claude Code's actual path encoding scheme. It likely uses URL-encoding or a different separator. Update the decoder accordingly. At minimum, document the known limitation.

---

#### H3: Tool Call to Tool Result Matching by Name is Lossy

**File:** `/Users/tyler/Dev/tools/distiller/scripts/export_chatml.py`, lines 84-89
**Description:** In `convert_turn_to_messages()`, the `tool_id_map` maps tool names to generated IDs. If an assistant turn has multiple tool calls to the same tool (e.g., two `Read` calls), the map will only contain the last generated ID for that tool name. All tool results for that tool name will then reference the same (last) tool call ID.

**Impact:** In the exported ChatML JSONL, multiple tool calls of the same type within one turn will have their results incorrectly associated. A fine-tuning dataset with incorrect tool_call_id mappings can teach the model wrong associations between tool invocations and their results.

**Remediation:** Maintain a list or counter per tool name, or match tool calls to results by position/order rather than by name alone. Consider passing tool_use_id through the pipeline from ingestion to export.

---

#### H4: PII Patterns Miss Common Sensitive Data Types

**File:** `/Users/tyler/Dev/tools/distiller/config/pii_patterns.yaml`
**Description:** The PII patterns are missing several common categories:
- **Phone numbers** (US and international formats)
- **SSN/Tax IDs** (e.g., `\d{3}-\d{2}-\d{4}`)
- **Credit card numbers** (Luhn-valid 13-19 digit sequences)
- **IP addresses** (both IPv4 and IPv6)
- **Slack/Discord webhooks** (contain tokens in URLs)
- **Database connection strings** (often contain credentials)
- **JWT tokens** (not just bearer format: `eyJ...`)
- **Anthropic API keys** (`sk-ant-...`)
- **OpenAI API keys** (`sk-...`)

**Impact:** Sensitive data types pass through the PII filter unredacted and end up in training JSONL files that may be shared or uploaded to third-party training services.

**Remediation:** Add patterns for the missing categories. Consider using a dedicated PII library like Microsoft's Presidio for broader coverage.

---

#### H5: `executescript()` Disables Foreign Key PRAGMA

**File:** `/Users/tyler/Dev/tools/distiller/scripts/init_db.py`, lines 50-56
**Description:** SQLite's `executescript()` method implicitly commits any pending transaction and then runs the script. The schema SQL file contains `PRAGMA foreign_keys = ON` at line 6, but PRAGMAs set within `executescript()` may not persist because `executescript()` starts a fresh implicit transaction context. The `PRAGMA foreign_keys = ON` on line 53 of init_db.py is set before `executescript()`, but `executescript()` commits first and runs in its own context, so the pragma may be reset.

More importantly, `PRAGMA foreign_keys` must be set per-connection in SQLite -- it is NOT persisted in the database file. Every consumer of the database must set it independently. While `ingest.py` and `log_event.py` both set it, the `cli.py` status command (line 487) and `export_sessions_from_db` in `ingest.py` (line 484) do NOT enable foreign keys on their connections.

**Impact:** Foreign key constraints are silently unenforced on connections that forget to set the pragma, allowing orphaned rows (turns without sessions, tool_calls without turns) to be inserted.

**Remediation:**
1. Create a shared `get_connection()` utility that always enables foreign keys.
2. Consider using WAL mode pragma for better concurrent read/write performance.

---

### MEDIUM

#### M1: No Schema Migration Support

**File:** `/Users/tyler/Dev/tools/distiller/scripts/init_db.py`, `/Users/tyler/Dev/tools/distiller/schema/raw_logs.sql`
**Description:** The schema uses `CREATE TABLE IF NOT EXISTS` which means `init_db.py` is idempotent for initial creation but cannot handle schema changes. There is no version tracking (`PRAGMA user_version`), no migration system, and no way to evolve the schema without manual intervention. Adding a column (e.g., for quality scores) requires users to manually ALTER their database or delete and recreate it.

**Impact:** Schema evolution requires data loss (drop and recreate) or manual SQL intervention. Users who upgrade Distiller will have schema mismatches that cause runtime errors.

**Remediation:** Add `PRAGMA user_version` tracking and a migration runner that applies incremental changes.

---

#### M2: Quality Scores Not Persisted to Database

**File:** `/Users/tyler/Dev/tools/distiller/scripts/score_quality.py`
**Description:** Quality scores are computed and written to a JSON file (`scored.json`), but are never written back to the SQLite database. The schema has no table for quality scores. This means:
- Incremental runs re-score all conversations every time
- There's no way to query quality scores from the database
- The scored.json intermediate file is deleted after export

**Impact:** Scoring work is thrown away after each run. LLM judge calls (which cost money via OpenRouter) are repeated unnecessarily on every full pipeline run.

**Remediation:** Add a `quality_scores` table to the schema and persist scores keyed by session_id. Check for existing scores during incremental runs.

---

#### M3: `score_quality.py` Uses `asyncio.run()` Inside Sync Loop

**File:** `/Users/tyler/Dev/tools/distiller/scripts/score_quality.py`, line 396
**Description:** Inside `score_with_llm_judge()`, the code calls `asyncio.run(baml_client.JudgeConversation(...))` which creates a new event loop per call. This is called in a loop for every conversation. `asyncio.run()` creates and destroys an event loop each time, adding overhead. More critically, if `score_conversations()` is ever called from an async context, `asyncio.run()` will raise a `RuntimeError` ("cannot be called from a running event loop").

**Impact:** Performance overhead from event loop creation per conversation. Fragile if the calling context becomes async.

**Remediation:** Use `asyncio.get_event_loop().run_until_complete()` with a persistent loop, or batch conversations and use `asyncio.gather()`.

---

#### M4: `overall` Score Calculation Inconsistent Between BAML and Fallback Paths

**File:** `/Users/tyler/Dev/tools/distiller/scripts/score_quality.py`, lines 405-412 vs. 439-442
**Description:** In the BAML path (line 405), overall is calculated as the average of exactly 4 normalized scores. In the fallback path (line 441), overall is `sum(normalized.values()) / len(normalized)`, but `normalized` may contain fewer than 4 keys if the LLM response is missing some fields, AND it includes `reasoning` (a string) after line 442 which would not affect the division but makes the dict structure inconsistent. If `reasoning` were somehow included in a future refactor, it would cause a type error.

**Impact:** Conversations scored via different code paths may have systematically different overall scores, leading to inconsistent quality filtering.

**Remediation:** Use the same explicit 4-key averaging in both paths. Validate that all 4 keys are present before computing overall.

---

#### M5: Bare `except:` Clauses Swallow All Errors

**Files:**
- `/Users/tyler/Dev/tools/distiller/scripts/storage.py`, line 132: `except:` in `S3Storage.exists()`
- `/Users/tyler/Dev/tools/distiller/distiller/cli.py`, line 121: `except:` in `check_ollama_running()`
- `/Users/tyler/Dev/tools/distiller/distiller/cli.py`, line 378: `except:` in init command
- `/Users/tyler/Dev/tools/distiller/distiller/cli.py`, line 527: `except:` in status command

**Description:** Bare `except:` catches everything including `KeyboardInterrupt`, `SystemExit`, and `MemoryError`. In `S3Storage.exists()`, it catches and silently ignores any S3 error, returning `False` even for permission denied or invalid credentials -- making S3 uploads silently go to the wrong place or fail to detect existing files.

**Impact:** Errors are silently swallowed, making debugging difficult. S3 storage adapter may report files as non-existent when they actually exist but are inaccessible.

**Remediation:** Replace bare `except:` with `except Exception:` at minimum, or catch specific exceptions (e.g., `botocore.exceptions.ClientError`).

---

#### M6: S3 `list_files()` Does Not Handle Pagination

**File:** `/Users/tyler/Dev/tools/distiller/scripts/storage.py`, lines 110-119
**Description:** `list_objects_v2` returns at most 1000 objects. If there are more, the response includes `IsTruncated: true` and a `ContinuationToken`, but the code does not check for or handle pagination.

**Impact:** If more than 1000 training files exist in the S3 bucket, `list_files()` silently returns an incomplete list.

**Remediation:** Add a pagination loop using `ContinuationToken`.

---

#### M7: Home Directory Replacement Pattern is Overly Aggressive

**File:** `/Users/tyler/Dev/tools/distiller/config/pii_patterns.yaml`, line 31
**Description:** The pattern `/Users/\\w+` matches any path starting with `/Users/` followed by a single word. This will incorrectly redact paths like `/Users/shared/resources` or match partial paths. It also only covers macOS paths, not Linux (`/home/username`) or Windows paths.

**Impact:** Non-PII paths may be incorrectly redacted, corrupting training data. Linux and Windows home directories are not normalized.

**Remediation:**
1. Make the pattern more specific or use the actual username from the environment.
2. Add Linux home directory pattern: `/home/\\w+`
3. Consider Windows paths: `C:\\Users\\\\\\w+`

---

### LOW

#### L1: `sessions.json` Export Lacks Ordering Guarantee

**File:** `/Users/tyler/Dev/tools/distiller/scripts/ingest.py`, lines 486-527
**Description:** `export_sessions_from_db()` queries `SELECT * FROM sessions` without an ORDER BY clause. While turns within a session are ordered by turn_number, sessions themselves have no guaranteed ordering.

**Impact:** Non-deterministic output ordering makes diffing pipeline runs difficult, though it doesn't affect correctness.

**Remediation:** Add `ORDER BY started_at` to the sessions query.

---

#### L2: `clean_content()` Only Strips Whitespace

**File:** `/Users/tyler/Dev/tools/distiller/scripts/parse.py`, lines 179-188
**Description:** The function claims to "normalize line endings" in the docstring but only calls `.strip()`. No actual line ending normalization (`\r\n` -> `\n`) is performed.

**Impact:** Minor: Windows-style line endings may persist in training data. Misleading docstring.

**Remediation:** Add `content.replace('\r\n', '\n').replace('\r', '\n')` before the strip.

---

#### L3: Tool Output Stored as Both JSON and Plain Text Inconsistently

**File:** `/Users/tyler/Dev/tools/distiller/scripts/log_event.py`, lines 186-187 vs. `/Users/tyler/Dev/tools/distiller/scripts/ingest.py`, lines 295-299
**Description:** In `log_event.py`, tool_output is stored as `json.dumps(data.get("tool_output"))` (always JSON-encoded). In `ingest.py`, tool_output is stored as raw strings extracted from content blocks. This means tool_output in the `tool_calls` table has inconsistent formats depending on the insertion source.

**Impact:** Code that reads tool_output must handle both formats, or may display JSON-encoded strings with escaped quotes.

**Remediation:** Standardize on one format (recommend raw text, with JSON parsing at read time if needed).

---

#### L4: Default PII Config Path Hardcoded to `/app/config/`

**File:** `/Users/tyler/Dev/tools/distiller/scripts/clean_pii.py`, line 297
**Description:** The default `--config` path is `/app/config/pii_patterns.yaml`, which looks like a Docker container path. When running outside Docker, users must always specify `--config`. The pipeline.py correctly computes the path relative to the project root, but standalone script usage will fail.

**Impact:** `clean_pii.py` fails when run standalone without `--config` flag outside Docker.

**Remediation:** Use a relative-to-script default like `Path(__file__).parent.parent / "config" / "pii_patterns.yaml"`.

---

#### L5: UUID-Based Tool Call IDs in Export Are Not Deterministic

**File:** `/Users/tyler/Dev/tools/distiller/scripts/export_chatml.py`, line 47
**Description:** `generate_tool_call_id()` uses `uuid.uuid4()`, meaning every pipeline run generates different IDs for the same tool calls. This makes output files non-reproducible.

**Impact:** Cannot diff or deduplicate outputs across runs. Minor for training purposes.

**Remediation:** Consider deterministic ID generation based on session_id + turn_number + tool index.

---

#### L6: `format_size()` Shadows Built-in `bytes`

**File:** `/Users/tyler/Dev/tools/distiller/distiller/cli.py`, line 61
**Description:** The parameter is named `bytes` which shadows the Python built-in `bytes` type within the function scope.

**Impact:** Cosmetic/linting issue, no runtime bug since the function doesn't use the `bytes` type.

**Remediation:** Rename the parameter to `size_bytes` or `num_bytes`.

---

## Positive Observations

1. **Schema design is solid.** Proper use of foreign keys with `ON DELETE CASCADE`, CHECK constraints on enums (`role`, `signal_type`, `outcome`), UNIQUE constraints on `(session_id, turn_number)`, and appropriate indexes for common query patterns.

2. **Idempotent ingestion.** The deduplication check in `session_exists()` prevents re-importing the same session, and the overall approach of check-then-skip is correct for the single-process case.

3. **PII redaction is defense-in-depth.** The system strips system noise tags, applies detection patterns, AND applies path normalization -- three layers of cleaning. The redaction log tracks counts without logging actual PII values.

4. **Quality scoring is well-designed.** The dual heuristic + LLM judge approach with configurable weighting, the score distribution tracking, and the tiered export system are thoughtful.

5. **Clean pipeline architecture.** The stage-by-stage design with intermediate files makes debugging easy. The state file for incremental runs is a good pattern.

6. **Error resilience in log_event.py.** The catch-all exception handler in `main()` ensures that hook failures never crash Claude Code, and errors are returned as structured JSON.

7. **Recursive PII cleaning of tool inputs.** `clean_tool_input()` handles nested dicts, lists, and strings, ensuring PII in complex tool arguments is caught.

8. **System noise stripping.** Removing `<system-reminder>`, `<command-message>`, and other injected tags prevents system artifacts from contaminating training data.

---

## Prioritized Remediation Roadmap

### Phase 1: Data Safety (Critical) -- Immediate

1. **C1:** Add per-session transaction boundaries in `ingest.py`
2. **C2:** Switch to `INSERT OR IGNORE` for session deduplication
3. **C3:** Fix turn_number race with atomic INSERT...SELECT
4. **H1:** Add `sessions_path` to cleanup; consider tempfiles for intermediates

### Phase 2: Data Accuracy (High) -- This Sprint

5. **H2:** Fix `decode_project_path()` to handle literal hyphens
6. **H3:** Fix tool_call_id mapping in export to handle duplicate tool names
7. **H4:** Expand PII patterns (phone, SSN, CC, IP, JWT, OpenAI/Anthropic keys)
8. **H5:** Create shared `get_connection()` with mandatory foreign key pragma

### Phase 3: Data Quality (Medium) -- Next Sprint

9. **M2:** Add quality_scores table and persist scores to database
10. **M1:** Add schema migration support with version tracking
11. **M5:** Replace bare `except:` with specific exception handling
12. **M4:** Standardize overall score calculation across code paths
13. **M6:** Add S3 pagination support
14. **M7:** Fix home directory pattern to cover Linux/Windows

### Phase 4: Polish (Low) -- Backlog

15. **L1-L6:** Deterministic ordering, line ending normalization, consistent tool_output format, fix default config path, deterministic IDs, parameter naming

---

*Review generated by Claude Opus 4.6 on 2026-04-10. All file paths are absolute.*
