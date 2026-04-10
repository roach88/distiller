# Performance Review: Distiller Pipeline

**Date:** 2026-04-10
**Reviewer:** performance-oracle
**Scope:** Full source review -- hot paths, I/O patterns, memory, algorithm complexity, database efficiency

---

## Executive Summary

Distiller has a clean, linear pipeline architecture that is adequate for small-to-medium workloads (hundreds of sessions) but will hit severe bottlenecks at scale. The two most critical issues are: (1) the entire dataset is materialized in memory as JSON at every pipeline stage, meaning memory usage scales linearly with corpus size with no upper bound, and (2) LLM scoring calls are made sequentially with no concurrency, making the scoring stage wall-clock-bound by N x latency-per-call. Secondary concerns include the N+1 query pattern in database export, per-message regex recompilation in the system noise path, and the tiered export re-reading the full scored JSON file three separate times.

---

## Findings

### CRITICAL

#### C1. Full Dataset Materialized in Memory at Every Pipeline Stage
**Files:** `pipeline.py` (lines 126-198), `scripts/parse.py` (line 31), `scripts/clean_pii.py` (line 232), `scripts/score_quality.py` (line 469), `scripts/export_chatml.py` (line 242)

**Description:** Each pipeline stage reads the entire JSON file into memory with `json.load()`, processes it, then writes the entire result back with `json.dump()`. The pipeline has 5 stages, so the full corpus exists in memory simultaneously during each transition. With large session corpora (thousands of sessions, each with hundreds of turns containing tool output), a single intermediate JSON file can easily reach hundreds of MB or multiple GB.

**Impact:** For a corpus of ~1000 sessions with average 50 turns each, the intermediate JSON files could be 500MB-2GB. Each `json.load()` call will allocate roughly 2-4x that in Python object overhead. This means peak memory usage of 2-8GB per stage, and the pipeline will OOM on machines with limited RAM or very large corpora.

**Remediation:**
- Switch intermediate format from monolithic JSON to streaming JSONL (one conversation per line). Each stage can then process one conversation at a time, keeping memory bounded to a single conversation.
- Alternatively, skip intermediate files entirely and pipe data through an in-process streaming architecture (generator pipeline).

---

#### C2. Sequential LLM Scoring -- No Concurrency
**Files:** `scripts/score_quality.py` (lines 484-518), `pipeline.py` (lines 169-175)

**Description:** `score_conversations()` iterates over every conversation in a serial for-loop, calling `score_with_llm_judge()` one at a time. Each call involves an HTTP round-trip (120s timeout for Ollama, 30s for OpenRouter). With `asyncio.run()` called per-conversation inside `score_with_llm_judge()` (line 396), this is doubly problematic: a new event loop is created and destroyed for every single conversation.

**Impact:** For 500 conversations, with an average 2-second round-trip per LLM call, total scoring time is ~17 minutes. With a 5-second local Ollama call, it's ~42 minutes. This is the dominant wall-clock cost of the pipeline, and it scales linearly with no parallelism.

**Remediation:**
- Use `asyncio.gather()` with a semaphore to batch concurrent LLM calls (e.g., 10-20 concurrent requests for cloud APIs, 2-4 for local Ollama).
- Create a single event loop at the top of `score_conversations()` instead of per-conversation `asyncio.run()`.
- Add a `--concurrency` flag to let users tune parallelism.

---

### HIGH

#### H1. N+1 Query Pattern in Database Export
**File:** `scripts/ingest.py`, function `export_sessions_from_db()` (lines 468-529)

**Description:** The export function queries all sessions, then for each session individually queries turns and tool_calls. This is a classic N+1 query pattern. For 1000 sessions, this executes 2001 SQL queries (1 + 1000 + 1000).

**Impact:** While SQLite is fast for local queries, this still adds unnecessary overhead. With 1000 sessions, the export stage takes several seconds of pure query overhead that could be reduced to 3 queries total.

**Remediation:**
- Fetch all turns and tool_calls in bulk with `ORDER BY session_id`, then group them in Python using `itertools.groupby()` or a dict accumulator.
- Alternatively, use a single JOIN query and reconstruct the hierarchy in Python.

---

#### H2. Tiered Export Re-reads Input File 3 Times
**File:** `scripts/export_chatml.py`, function `export_tiered_datasets()` (lines 340-435)

**Description:** `export_tiered_datasets()` calls `export_to_chatml()` three times (once per tier), and each call does `json.load()` on the full scored conversations file. The same large JSON file is parsed from disk three times.

**Impact:** For a 500MB scored.json file, this means ~1.5GB of JSON parsing I/O and ~6-12GB of transient memory allocations across the three passes.

**Remediation:**
- Load the data once, partition conversations into tiers in memory, then write each tier's output file in a single pass.
- Better yet, combine with the streaming fix from C1 to process once and route to multiple output file handles.

---

#### H3. Per-Session Database Transaction (No Batching)
**File:** `scripts/ingest.py`, function `ingest_backfill()` (lines 392-437)

**Description:** The backfill function calls `ingest_session_file()` for each file, which does individual INSERT statements. While there is a single `conn.commit()` at the end (line 432), foreign key checking and individual INSERT execution still incur per-row overhead. More critically, the `session_exists()` check (line 247) executes a SELECT for every session file.

**Impact:** With 1000 session files, this is 1000+ SELECT queries just for existence checks, plus thousands of individual INSERTs for turns and tool_calls.

**Remediation:**
- Batch existence checks: `SELECT id FROM sessions WHERE id IN (?, ?, ...)` with chunked parameter lists.
- Use `executemany()` for turn and tool_call insertions.
- Add `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL` for faster writes.

---

#### H4. PII Regex Patterns Applied Without Short-Circuit
**File:** `scripts/clean_pii.py`, function `redact_text()` (lines 97-130)

**Description:** Every text field in every message goes through ALL detection patterns and ALL replacement patterns, regardless of whether the text is likely to contain PII. The system noise patterns (line 60-68) use `re.DOTALL` with `.*?` which forces backtracking across the entire string for every pattern. Additionally, `strip_system_noise()` calls `pattern.findall()` followed by `pattern.sub()` on the same text, effectively running each regex twice.

**Impact:** For a corpus with 50,000 text fields (turns + tool inputs + tool outputs), each field is matched against ~12 patterns. The `.*?` patterns with DOTALL on long text fields (tool outputs can be thousands of characters) are particularly expensive due to backtracking.

**Remediation:**
- Skip `findall()` before `sub()` -- just use `subn()` which returns the count and the substituted string in a single pass.
- Add a quick pre-check: if text doesn't contain `<` character, skip system noise patterns entirely.
- Consider compiling all detection patterns into a single alternation regex for a single-pass scan.
- For very long tool outputs (>10KB), consider truncating before PII scanning since these are typically code/log output unlikely to contain PII.

---

#### H5. `asyncio.run()` Called Per-Conversation for BAML Scoring
**File:** `scripts/score_quality.py`, line 396

**Description:** When BAML is available, `asyncio.run()` is called inside `score_with_llm_judge()` for every single conversation. Creating and tearing down an event loop per call is expensive and prevents any form of async batching.

**Impact:** Event loop creation overhead is ~1ms per call, which is negligible per-call but adds up. The real cost is architectural: this design makes it impossible to parallelize BAML calls without restructuring.

**Remediation:**
- Restructure `score_conversations()` to be async, create one event loop, and use `asyncio.gather()` for concurrent BAML calls.
- Or use BAML's sync client if available.

---

### MEDIUM

#### M1. Intermediate Files Written to Disk Between Every Stage
**File:** `pipeline.py` (lines 94-99, 126-198)

**Description:** The pipeline writes `sessions.json`, `conversations.json`, `cleaned.json`, `scored.json`, and the final JSONL output as separate disk I/O operations. Each file is the full corpus serialized as pretty-printed JSON (`indent=2`), which is ~2x larger than compact JSON.

**Impact:** For a moderate corpus, the pipeline writes ~2.5GB of intermediate data to disk (5 files x ~500MB each with indent=2). This is pure waste I/O.

**Remediation:**
- Remove `indent=2` from intermediate files (saves ~40-50% disk I/O).
- Better: pass data in-memory between stages instead of serializing to disk. The pipeline already imports all stage functions directly.
- Keep disk serialization only for `sessions.json` (the DB export) since subsequent stages could operate in-memory.

---

#### M2. `log_event.py` Opens a New DB Connection Per Event
**File:** `scripts/log_event.py`, functions `log_session_start()`, `log_turn()`, `log_tool_call()` (lines 58, 119, 178)

**Description:** Each event handler calls `get_connection()` which opens a new SQLite connection, executes one query, commits, and closes. During active Claude Code sessions, this can mean dozens of connection open/close cycles per minute.

**Impact:** SQLite connection overhead is ~1-2ms per open/close. For a session with 100 turns and 200 tool calls, this is ~300 connection cycles = ~0.5s of pure overhead. The `log_tool_call()` function (line 161-173) can open two separate connections when `turn_id` is not provided.

**Remediation:**
- Use a single connection for the `process_event()` function, passing it down to handlers.
- For the `log_tool_call` double-connection case, refactor to use one connection with a transaction.

---

#### M3. Full Session File List Materialized Before Processing
**File:** `scripts/ingest.py`, line 420

**Description:** `list(find_session_files(...))` materializes all session file paths into a list before processing begins. The generator `find_session_files()` is designed to yield lazily, but the `list()` call defeats this.

**Impact:** For 10,000 session files, this allocates a list of 10,000 Path objects (~1MB). Not a major memory concern, but it also requires stating every file upfront (for `since_timestamp` filtering at line 115), adding latency before processing begins.

**Remediation:**
- If the total count is not needed for progress reporting, process the generator directly.
- If count is needed, use a two-pass approach or update progress with a running count.

---

#### M4. `json.dumps()` Called Per-Tool-Input During Ingest
**File:** `scripts/ingest.py`, line 338

**Description:** During `insert_turns_and_tools()`, `json.dumps()` is called for each tool_input individually. If tool inputs are already JSON strings from the parsed JSONL, this is a serialize-deserialize round-trip.

**Impact:** Minor per-call, but with thousands of tool calls across a large corpus, the cumulative serialization cost adds up.

**Remediation:**
- Check if `tool_input` is already a string before calling `json.dumps()`.

---

#### M5. `re.sub(r'\n{3,}', '\n\n', result)` on Every Text Field
**File:** `scripts/clean_pii.py`, line 93

**Description:** This regex is compiled on every call to `strip_system_noise()`. While Python caches recently compiled regexes, this is still overhead when applied to tens of thousands of text fields.

**Remediation:**
- Pre-compile this pattern at module level alongside `SYSTEM_NOISE_PATTERNS`.

---

#### M6. No Database Indexes Leveraged for Incremental Export
**File:** `scripts/ingest.py`, function `export_sessions_from_db()` (lines 468-529)

**Description:** When exporting, the function queries `SELECT * FROM sessions` with no filtering for incremental mode. Even in incremental mode, ALL sessions are exported from the DB, not just new ones.

**Impact:** As the database grows, the export stage processes the entire history every run, even when only a few new sessions were added.

**Remediation:**
- Add a `since_timestamp` parameter to `export_sessions_from_db()` to filter by `started_at`.
- Use the existing `idx_sessions_started_at` index.

---

### LOW

#### L1. CLI Startup Imports Rich, Click, and Requests Eagerly
**File:** `distiller/cli.py` (lines 13-26)

**Description:** The CLI module imports `click`, `rich`, `json`, `sqlite3`, `subprocess`, and `datetime` at module level. The `check_ollama_running()` function also imports `requests`. For simple commands like `distiller paths`, this adds ~200-400ms of import overhead.

**Impact:** Noticeable startup latency for quick commands, but acceptable for a CLI tool that runs infrequently.

**Remediation:**
- Lazy-import heavy dependencies (`rich`, `requests`) only in the functions that need them.

---

#### L2. `format_size()` Uses Floating-Point Division Loop
**File:** `distiller/cli.py` (lines 61-67)

**Description:** The `format_size()` function mutates the `bytes` parameter (shadowing the builtin) through a division loop. Functionally correct but shadows a builtin name.

**Impact:** Negligible performance impact. Style issue only.

**Remediation:**
- Rename parameter to `size_bytes` to avoid shadowing.

---

#### L3. `decode_project_path()` Naive Dash Replacement
**File:** `scripts/ingest.py` (lines 58-69)

**Description:** The project path decoder replaces ALL dashes with slashes. This will incorrectly decode project names or usernames that contain dashes (e.g., `my-project` becomes `my/project`).

**Impact:** Correctness issue more than performance, but incorrectly decoded paths could cause project filtering to miss sessions.

**Remediation:**
- This is a known limitation of Claude Code's encoding. Document it, or use a more sophisticated decoder if Claude Code provides one.

---

#### L4. S3 `list_objects_v2` Not Paginated
**File:** `scripts/storage.py`, line 112

**Description:** `list_objects_v2` returns at most 1000 objects per call, but the code does not handle pagination (`NextContinuationToken`).

**Impact:** If more than 1000 files exist in the S3 prefix, not all will be listed.

**Remediation:**
- Use a paginator: `client.get_paginator('list_objects_v2')`.

---

#### L5. `generate_tool_call_id()` Uses Full UUID
**File:** `scripts/export_chatml.py`, line 47

**Description:** `uuid.uuid4().hex[:24]` is called per tool call during export. UUID generation involves OS-level entropy which is slightly slower than a simple counter.

**Impact:** Negligible for typical workloads. Only relevant at extreme scale (millions of tool calls).

**Remediation:**
- No action needed for current scale.

---

## Positive Observations

1. **Idempotent ingestion.** The `session_exists()` check before insertion (ingest.py:247) prevents duplicate data, enabling safe re-runs.

2. **Incremental processing support.** The `since_timestamp` filter in `find_session_files()` and the state file mechanism enable efficient incremental runs, avoiding full reprocessing.

3. **PII patterns are pre-compiled.** The `compile_patterns()` function (clean_pii.py:31) compiles regex patterns once and reuses the compiled objects, avoiding per-match compilation overhead for the main patterns.

4. **Lazy S3 client initialization.** `S3Storage` uses a `@property` to defer `boto3.client` creation until first use (storage.py:92), avoiding import and connection overhead when S3 is not used.

5. **Clean pipeline stage separation.** Each stage is a standalone module with a clear function signature, making it straightforward to optimize individual stages or replace them with more performant implementations.

6. **Sensible database indexing.** The schema (raw_logs.sql) includes indexes on foreign keys and commonly queried columns, which will help as data grows.

7. **Tool result truncation.** `format_tool_result()` in parse.py (line 154) truncates tool outputs to 2000 chars, preventing massive tool outputs from bloating the training data.

---

## Prioritized Remediation Roadmap

### Phase 1: Quick Wins (estimated effort: 1-2 days)
These require minimal refactoring and deliver immediate improvement:

1. **Remove `indent=2` from intermediate JSON writes** (M1) -- single-line change per file, ~40% I/O reduction.
2. **Use `subn()` instead of `findall()` + `sub()`** (H4) -- eliminates double regex execution in PII cleaning.
3. **Pre-compile the `\n{3,}` regex** (M5) -- move to module-level constant.
4. **Add SQLite WAL mode and tuning PRAGMAs** (H3) -- add `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;` to connection setup.
5. **Fix the double-connection in `log_tool_call()`** (M2) -- pass connection to sub-queries.

### Phase 2: Structural Improvements (estimated effort: 3-5 days)
These require moderate refactoring but address the highest-impact issues:

6. **Batch N+1 queries in `export_sessions_from_db()`** (H1) -- fetch all turns/tool_calls in bulk, group in Python.
7. **Load scored.json once for tiered export** (H2) -- load data once, partition, write three files.
8. **Add incremental export filtering** (M6) -- pass `since_timestamp` to the DB export query.
9. **Pass data in-memory between pipeline stages** (M1) -- eliminate intermediate file I/O for parse -> clean -> score -> export.

### Phase 3: Concurrency and Scaling (estimated effort: 5-7 days)
These are the highest-impact changes but require the most refactoring:

10. **Parallelize LLM scoring calls** (C2, H5) -- restructure to async with semaphore-bounded concurrency.
11. **Switch to streaming JSONL for intermediate data** (C1) -- process one conversation at a time to bound memory.
12. **Batch database insertions with `executemany()`** (H3) -- accumulate rows and insert in batches of 500-1000.

### Phase 4: Polish (as needed)
13. **Lazy CLI imports** (L1) -- defer `rich` and `requests` imports.
14. **S3 pagination** (L4) -- use boto3 paginator.
15. **Investigate `asyncio.run()` overhead** in BAML path -- profile to confirm whether it is material.
