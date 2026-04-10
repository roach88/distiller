# Pattern Recognition Review -- Distiller Codebase

**Reviewer:** Claude Opus 4.6 (1M context)
**Date:** 2026-04-10
**Scope:** All source files (distiller/, scripts/, config/, components/, baml_src/, pipeline.py, schema/)
**Focus:** Design patterns, anti-patterns, code duplication, naming consistency, error handling, style uniformity

---

## Executive Summary

Distiller is a well-structured pipeline tool with clean separation of concerns across its six processing stages. The codebase demonstrates solid foundational patterns (ABC-based storage adapters, dataclass-based scoring, BAML-with-fallback for structured LLM output) but suffers from significant code duplication in path resolution, database connection management, and error handling boilerplate. Three functions named `get_db_path()` exist across different files with identical implementations, and the "load JSON / process / write JSON / print or return stats" pattern is copy-pasted across every pipeline script without a shared abstraction.

---

## Findings

### CRITICAL

*No critical findings (no security vulnerabilities, data corruption risks, or crashes in the happy path).*

---

### HIGH

#### H1. Triplicated `get_db_path()` / `get_project_root()` -- Shotgun Surgery Risk

**Files:** `distiller/cli.py:37-43`, `scripts/ingest.py:45-55`, `scripts/log_event.py:22-32`

**Description:** Three independent implementations of `get_db_path()` exist, each reading `DISTILLER_DB_PATH` from the environment and falling back to `<project_root>/data/raw_logs.db`. Two files also define their own `get_project_root()`. If the database location logic changes (e.g., XDG compliance, platform-specific paths), all three must be updated in lockstep.

**Impact:** Maintenance burden; high likelihood of drift. A future developer changing one copy will forget the others.

**Remediation:** Extract a single canonical `distiller.paths` module exporting `get_project_root()`, `get_db_path()`, `get_output_dir()`, `get_config_path()`, `get_state_file()`. All consumers import from there.

---

#### H2. Duplicated LLM Config-to-Environment Setup

**Files:** `scripts/score_quality.py:607-611`, `pipeline.py:152-156`

**Description:** The exact same four-line block that sets `OPENROUTER_MODEL`, `OPENROUTER_BASE_URL`, `OPENROUTER_SITE_URL`, and `OPENROUTER_APP_NAME` from the YAML config appears in both files. This is the "bridge" between the YAML config and BAML's `env.*` references.

```python
os.environ['OPENROUTER_MODEL'] = config.get('model', 'x-ai/grok-code-fast-1')
openrouter_config = config.get('openrouter', {})
os.environ['OPENROUTER_BASE_URL'] = openrouter_config.get('base_url', ...)
os.environ['OPENROUTER_SITE_URL'] = openrouter_config.get('site_url', ...)
os.environ['OPENROUTER_APP_NAME'] = openrouter_config.get('app_name', ...)
```

**Impact:** If a new env var is added or defaults change, both sites must be updated. The fallback defaults are already slightly different between the two copies.

**Remediation:** Add a `sync_config_to_env(config: dict)` function to `distiller/llm_providers.py` and call it from both sites.

---

#### H3. Bare `except:` Clauses Silently Swallow Errors

**Files:** `distiller/cli.py:121, 142, 378, 527, 765` (five instances)

**Description:** Multiple bare `except:` clauses catch and discard all exceptions, including `KeyboardInterrupt` and `SystemExit`. The most dangerous is `cli.py:121` (`check_ollama_running`) and `cli.py:142` (`get_ollama_models`) which catch everything including network errors, import errors, and OOM errors, returning empty/false results with no logging.

**Impact:** Debugging failures in Ollama integration becomes nearly impossible -- errors are silently eaten. Users see "Ollama not running" when the real issue could be a corrupted JSON response, DNS failure, or missing `requests` package.

**Remediation:** At minimum, catch `Exception` instead of bare `except:`. Better: catch the specific expected exceptions (`requests.RequestException`, `subprocess.SubprocessError`, `json.JSONDecodeError`) and log unexpected ones.

---

#### H4. `asyncio.run()` Called Per Conversation Inside a Loop

**File:** `scripts/score_quality.py:393`

**Description:** `score_with_llm_judge()` calls `asyncio.run(baml_client.JudgeConversation(...))` for each conversation. This creates and destroys a new event loop per invocation. When `score_conversations()` iterates over hundreds of conversations, this is both slow (no batching/concurrency) and fragile (event loop lifecycle issues).

**Impact:** Performance -- LLM judge scoring is serialized with per-call overhead. If called from within an existing async context, `asyncio.run()` will raise `RuntimeError`.

**Remediation:** Make `score_conversations()` async and use `asyncio.gather()` with a semaphore for controlled concurrency, or use BAML's sync client if available. At minimum, create the event loop once outside the loop.

---

### MEDIUM

#### M1. Duplicated JSON-File Pipeline Script Boilerplate

**Files:** `scripts/parse.py`, `scripts/clean_pii.py`, `scripts/score_quality.py`, `scripts/export_chatml.py`

**Description:** Every pipeline script follows the identical pattern:
1. `argparse` with `--input`, `--output`, `--json` flags
2. Check `args.input.exists()`
3. `try/except` with JSON or stderr error output
4. `json.load()` input, extract `"conversations"` key, process, `json.dump()` output
5. Return stats dict

This is copy-pasted across all four files with minor variations.

**Impact:** Adding a new pipeline stage requires copying ~40 lines of boilerplate. Inconsistencies creep in (e.g., `clean_pii.py` defaults `--config` to `/app/config/pii_patterns.yaml` -- a Docker path -- while the CLI defaults to the relative project path).

**Remediation:** Create a `scripts/base.py` with a `PipelineStep` base class or decorator that handles argument parsing, file I/O, error formatting, and stats reporting. Each script becomes a thin wrapper.

---

#### M2. `sys.path.insert(0, ...)` Hack for Imports

**File:** `scripts/score_quality.py:34`

**Description:** `sys.path.insert(0, str(Path(__file__).parent.parent))` is used to import from the `distiller` package. This is fragile and order-dependent.

**Impact:** If the project is installed as a package (`pip install -e .`), this is unnecessary. If not, it creates import ambiguity and makes the module harder to test.

**Remediation:** Ensure the project is always installed in development mode (`pip install -e .` or `uv pip install -e .`) so that `distiller.*` is importable without path manipulation. Remove the `sys.path` hack.

---

#### M3. Database Connection Not Used as Context Manager

**Files:** `scripts/ingest.py:416-435`, `scripts/log_event.py:58-74, 89-101, 119-141, 163-194`

**Description:** Database connections are managed with `try/finally: conn.close()` throughout. In `log_event.py`, `get_connection()` is called multiple times per event (once to find the turn_id, once to insert) -- opening and closing separate connections.

**Impact:** Not a bug but creates unnecessary boilerplate and risks connection leaks if an exception is raised between `get_connection()` and the `try` block. Multiple connections per event is inefficient.

**Remediation:** Use `sqlite3.connect()` as a context manager (`with sqlite3.connect(db_path) as conn:`) for automatic commit/rollback. In `log_event.py`, refactor to pass a single connection through the call chain or use a connection pool.

---

#### M4. `requests` Import at Module Top Level Despite Optional Dependency

**File:** `distiller/llm_providers.py:25`

**Description:** `requests` is imported unconditionally at the top of `llm_providers.py`, but `OpenAI` is imported conditionally with a try/except (lines 20-23). The inconsistency means if `requests` is missing, the entire module fails to import -- even if the user only wants the OpenRouter provider (which uses the `openai` package, not `requests`).

**Impact:** Users who install only `openai` (for OpenRouter) without `requests` will get an import error even though they don't need Ollama.

**Remediation:** Import `requests` inside `OllamaProvider.__init__()` or guard it with the same try/except pattern used for `OpenAI`.

---

#### M5. Hardcoded `/app/config/pii_patterns.yaml` Docker Path

**File:** `scripts/clean_pii.py:296`

**Description:** The default value for `--config` is `/app/config/pii_patterns.yaml`, which is a container path. When run locally (the common case per the CLI), this path won't exist. The `pipeline.py` orchestrator always passes the correct path, so this only matters when running `clean_pii.py` standalone.

**Impact:** Standalone execution of `clean_pii.py` without `--config` fails with a confusing "Config file not found" error pointing to a Docker path.

**Remediation:** Default to `Path(__file__).parent.parent / "config" / "pii_patterns.yaml"` like other scripts do, or set it to `None` and resolve in the function.

---

#### M6. Inconsistent Return Value Patterns in `main()` Functions

**Files:** All scripts and `pipeline.py`

**Description:** Some `main()` functions use `return 0`/`return 1`, others use bare `return`, and `init_db.py:161` uses `exit(main())` while all others use `sys.exit(main())`. Additionally, `setup_schedule.py:main()` returns `None` implicitly (no return statement).

**Impact:** Minor but indicates lack of a consistent convention. `exit()` vs `sys.exit()` behaves differently in some edge cases (e.g., `finally` blocks, atexit handlers).

**Remediation:** Standardize on `sys.exit(main())` everywhere with explicit `return 0` / `return 1` in all `main()` functions.

---

#### M7. `tool_id_map` Collision in `export_chatml.py`

**File:** `scripts/export_chatml.py:85-89`

**Description:** When an assistant turn has multiple tool calls with the same tool name (e.g., two `Read` calls), `tool_id_map[tool_name] = tool_id` overwrites the first ID. This means the second `Read` tool result gets mapped to the second `Read` call's ID, while the first `Read` result gets the wrong ID.

```python
tool_id_map = {}  # Map tool name to ID for results
for tc in tool_calls:
    tool_id = generate_tool_call_id()
    tool_name = tc.get("name", "unknown")
    tool_id_map[tool_name] = tool_id  # <-- overwrites!
```

**Impact:** Training data corruption -- tool results will be associated with the wrong tool calls in conversations that make multiple calls to the same tool (which is common in coding assistant sessions, e.g., reading multiple files).

**Remediation:** Use a list or index-based mapping instead of name-based. Match tool results to tool calls by position rather than by name.

---

#### M8. `format_size` Parameter Shadows Built-in

**File:** `distiller/cli.py:61`

**Description:** `def format_size(bytes: int) -> str:` uses `bytes` as a parameter name, shadowing the Python built-in `bytes` type.

**Impact:** Minor -- the built-in `bytes` type cannot be referenced inside this function. No current impact but could cause subtle bugs if the function is extended.

**Remediation:** Rename parameter to `size_bytes` or `num_bytes`.

---

### LOW

#### L1. Unused `import requests` in `score_quality.py`

**File:** `scripts/score_quality.py:31`

**Description:** `requests` is imported at the top of the file but never used directly. All HTTP calls go through `LLMProvider` instances from `llm_providers.py`.

**Impact:** Unnecessary dependency import; may cause import failure if `requests` is not installed.

**Remediation:** Remove the import.

---

#### L2. `clean_tool_input` Uses `any` as Type Annotation

**File:** `scripts/clean_pii.py:191`

**Description:** `def clean_tool_input(tool_input: any, ...)` uses lowercase `any` which in Python 3.x is the built-in function, not the typing annotation `Any`. This works but is incorrect typing.

**Impact:** Type checkers will flag this. No runtime impact.

**Remediation:** Change to `from typing import Any` and use `Any`, or for Python 3.11+, keep it but document the intent.

---

#### L3. Unused `import re` in `scripts/ingest.py`

**File:** `scripts/ingest.py:17`

**Description:** `re` is imported but never used in the file.

**Impact:** Dead import.

**Remediation:** Remove.

---

#### L4. `JUDGE_PROMPT` Template Duplicates BAML Prompt

**Files:** `scripts/score_quality.py:299-315` vs `baml_src/functions.baml:7-22`

**Description:** The LLM judge prompt exists in two places: the BAML function definition and the Python fallback `JUDGE_PROMPT` string. They are slightly different (the Python version includes `IMPORTANT: Respond with ONLY valid JSON` while the BAML version uses `{{ ctx.output_format }}`).

**Impact:** If scoring criteria change, both must be updated. The Python fallback uses a different prompt than BAML, which means the two scoring paths may produce different results for identical conversations.

**Remediation:** If BAML is the preferred path, consider removing the fallback prompt or generating it from the BAML definition. At minimum, document that these must stay in sync.

---

#### L5. Component YAML Files Reference Docker Image But No Dockerfile Exists

**Files:** `components/clean_pii.yaml`, `components/ingest.yaml`, `components/parse.yaml`

**Description:** All three component manifests reference `image: distiller-pipeline:latest` but no Dockerfile is present in the repository. These appear to be container pipeline definitions (possibly for Kubeflow or a similar orchestrator).

**Impact:** Components are non-functional as-is. No impact on the local CLI workflow.

**Remediation:** Either add the Dockerfile and document the container workflow, or add a note to the component YAML files that they are future/planned infrastructure.

---

#### L6. `sessions_path` Intermediate File Not Cleaned Up

**File:** `pipeline.py:229`

**Description:** `sessions_path` (`output/sessions.json`) is not included in the intermediate file cleanup list. The other four intermediate files (`conversations.json`, `cleaned.json`, `scored.json`, `redaction_log.json`) are cleaned up.

**Impact:** Stale `sessions.json` left in output directory after each run.

**Remediation:** Add `sessions_path` to the cleanup list on line 229.

---

#### L7. `score_quality.py` Has Conflicting `--llm-judge` and `--no-llm-judge` Flags

**File:** `scripts/score_quality.py:569-574`

**Description:** Both `--llm-judge` and `--no-llm-judge` are defined as argparse flags. Line 600 checks `if args.llm_judge and not args.no_llm_judge`, but passing both flags together has undefined intent. The `--no-llm-judge` flag is redundant since omitting `--llm-judge` already disables LLM scoring.

**Impact:** User confusion. No functional bug.

**Remediation:** Remove `--no-llm-judge`; the default behavior (no flag = no LLM judge) is already correct.

---

#### L8. Magic Numbers in Heuristic Scoring

**File:** `scripts/score_quality.py:99, 103, 126-134, 157-166`

**Description:** Heuristic scoring functions use hardcoded thresholds (e.g., `len(output) > 10`, response length brackets of 50/200/500/1500, exchange counts of 1/3/6/12) without explanation or configuration.

**Impact:** Tuning requires code changes rather than config changes. The meaning of thresholds is not documented.

**Remediation:** Move thresholds to `config/scoring.yaml` or at minimum define them as named constants with docstrings at module level.

---

## Positive Observations

1. **Clean pipeline architecture.** The six-stage pipeline (ingest -> parse -> clean -> score -> export -> upload) is well-decomposed with clear data contracts between stages (JSON files with documented schemas).

2. **Good use of the Strategy pattern** in `scripts/storage.py` -- the `StorageAdapter` ABC with `LocalStorage` and `S3Storage` implementations is textbook. The factory function `get_storage()` provides a clean creation interface.

3. **BAML integration is well-handled.** The graceful fallback from BAML structured outputs to manual JSON parsing (`score_quality.py:389-443`) means the system works whether or not BAML is installed.

4. **Idempotent ingestion.** `ingest.py` checks for existing sessions before insertion, making re-runs safe. This is important for a tool that runs on a cron schedule.

5. **Tiered quality export.** The three-tier dataset export (high/good/diverse quality) is a thoughtful feature for fine-tuning workflows where you want to experiment with training data quality thresholds.

6. **PII redaction design.** Separating patterns into a YAML config, compiling regexes for reuse, and logging redaction counts (not values) shows good security awareness.

7. **Incremental processing with state.** The timestamp-based incremental mode (`--incremental` flag with `.distiller_state.json`) is a practical optimization for weekly cron runs.

8. **Good CLI UX.** The Click-based CLI with `rich` formatting, `Panel`, and `Table` output provides a polished user experience. The `distiller init` wizard is well-structured.

---

## Prioritized Remediation Roadmap

### Phase 1: Fix Correctness Issues (Immediate)

| ID | Finding | Effort |
|----|---------|--------|
| M7 | Fix `tool_id_map` collision in export_chatml.py | Small |
| H3 | Replace bare `except:` with specific exception handling | Small |
| L6 | Add `sessions_path` to intermediate file cleanup | Trivial |

### Phase 2: Reduce Duplication (Next Sprint)

| ID | Finding | Effort |
|----|---------|--------|
| H1 | Extract `distiller.paths` module for all path resolution | Medium |
| H2 | Extract `sync_config_to_env()` into `llm_providers.py` | Small |
| M5 | Fix hardcoded Docker default path in `clean_pii.py` | Trivial |
| L4 | Reconcile duplicated judge prompts (Python + BAML) | Small |

### Phase 3: Improve Architecture (Future)

| ID | Finding | Effort |
|----|---------|--------|
| M1 | Create `PipelineStep` base class for script boilerplate | Medium |
| M2 | Remove `sys.path` hack; rely on package installation | Small |
| M3 | Refactor DB connections to use context managers | Medium |
| H4 | Optimize async LLM calls with event loop reuse | Medium |

### Phase 4: Polish (Low Priority)

| ID | Finding | Effort |
|----|---------|--------|
| M4 | Guard `requests` import in `llm_providers.py` | Trivial |
| M6 | Standardize `main()` return patterns and `sys.exit` | Small |
| L1-L3 | Remove dead imports | Trivial |
| L7 | Remove redundant `--no-llm-judge` flag | Trivial |
| L8 | Externalize heuristic scoring thresholds | Medium |
| M8 | Rename `bytes` parameter in `format_size()` | Trivial |
| L5 | Document or remove container component YAMLs | Small |
