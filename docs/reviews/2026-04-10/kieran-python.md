# Distiller — Python Code Quality Review

**Reviewer:** Kieran (Python Code Quality)  
**Date:** 2026-04-10  
**Scope:** All Python source files (excluding `.venv/` and `tests/`)  
**Files Reviewed:** 12

---

## Executive Summary

Distiller is a well-structured data pipeline with clear separation of concerns and a consistent architecture across its scripts. However, it suffers from systemic issues in three areas: **bare except clauses** that silently swallow errors (making debugging nearly impossible), **inconsistent and incomplete type annotations** throughout, and **repeated code patterns** (particularly `get_db_path()` defined three times identically). The codebase is functional but would benefit from a hardening pass focused on error handling, type safety, and eliminating duplication.

---

## Findings by Severity

### CRITICAL

#### C1. Bare `except` clauses silently swallow errors

**Files:** `distiller/cli.py` (lines 121, 142, 378, 526, 765), `scripts/storage.py` (line 133)

**Description:** Six instances of bare `except:` with no exception type, no logging, and no re-raise. These suppress all exceptions including `KeyboardInterrupt`, `SystemExit`, `MemoryError`, and `RecursionError`.

```python
# cli.py:121 — check_ollama_running()
except:
    return False

# cli.py:142 — get_ollama_models()
except:
    return []

# cli.py:378 — init command, db import check
except:
    console.print(f"   [green]✓[/green] Import complete")

# cli.py:526-527 — status command, state file parsing
except:
    pass

# cli.py:765 — cron command, plist reading
except:
    console.print("   [yellow]![/yellow] Could not read schedule")

# storage.py:133 — S3Storage.exists()
except:
    return False
```

**Impact:** Debugging failures becomes impossible when exceptions are silently consumed. `KeyboardInterrupt` suppression means Ctrl+C cannot exit cleanly. `SystemExit` suppression means `sys.exit()` calls are ignored.

**Remediation:** Replace every bare `except:` with the specific exception type(s) expected:
- Network calls: `except (requests.RequestException, ConnectionError)`
- JSON/file parsing: `except (json.JSONDecodeError, OSError, KeyError)`
- Subprocess calls: `except (subprocess.SubprocessError, FileNotFoundError)`
- S3 operations: `except self.client.exceptions.ClientError` or `except Exception`
- At minimum: `except Exception` (preserves `KeyboardInterrupt`/`SystemExit`)

---

#### C2. `asyncio.run()` called inside synchronous pipeline — event loop collision

**File:** `scripts/score_quality.py` (line 396)

**Description:** `score_with_llm_judge()` calls `asyncio.run()` for each conversation inside a synchronous `for` loop. If this code is ever called from an already-running async context (e.g., a Jupyter notebook, an async web framework, or any async test runner), `asyncio.run()` will raise `RuntimeError: This event loop is already running`.

```python
score = asyncio.run(baml_client.JudgeConversation(conversation=formatted))
```

**Impact:** The BAML scoring path will crash in any async-aware environment.

**Remediation:** Use `asyncio.get_event_loop()` with a check, or make the scoring pipeline properly async. Alternatively, use `nest_asyncio` as a compatibility shim, or refactor to use `asyncio.run()` only at the top level:
```python
# Option 1: Safe wrapper
try:
    loop = asyncio.get_running_loop()
    # Already in async context — schedule as task
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor() as pool:
        score = loop.run_in_executor(pool, lambda: asyncio.run(...))
except RuntimeError:
    score = asyncio.run(baml_client.JudgeConversation(conversation=formatted))
```

---

### HIGH

#### H1. `format_size()` shadows built-in `bytes`

**File:** `distiller/cli.py` (line 61)

**Description:** The parameter name `bytes` shadows Python's built-in `bytes` type within the function scope.

```python
def format_size(bytes: int) -> str:
    """Format bytes as human-readable size."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes < 1024:
            return f"{bytes:.1f} {unit}"
        bytes /= 1024  # Also: int becomes float after division
    return f"{bytes:.1f} TB"
```

**Impact:** Cannot use `bytes` type inside this function. The variable also silently changes type from `int` to `float` after the first division (`/=` always produces float).

**Remediation:** Rename parameter to `size_bytes` or `num_bytes`. Use `float` as the declared type or cast upfront.

---

#### H2. `sys.path.insert(0, ...)` for import resolution

**File:** `scripts/score_quality.py` (line 34)

**Description:** Manipulates `sys.path` to import from the parent package:
```python
sys.path.insert(0, str(Path(__file__).parent.parent))
from distiller.llm_providers import create_llm_provider, LLMProvider, load_scoring_config
```

**Impact:** Fragile import that breaks if the directory structure changes. Can cause import shadowing if another `distiller` package exists on the path.

**Remediation:** Since `pyproject.toml` already defines `scripts` as a wheel package, use proper relative imports or configure the project as an installable package with `pip install -e .`. The scripts should import via the installed package.

---

#### H3. `get_db_path()` defined identically in three files

**Files:** `distiller/cli.py` (line 37), `scripts/ingest.py` (line 50), `scripts/log_event.py` (line 27)

**Description:** The same function with the same logic is copy-pasted across three files:
```python
def get_db_path() -> Path:
    env_path = os.environ.get("DISTILLER_DB_PATH")
    if env_path:
        return Path(env_path)
    return get_project_root() / "data" / "raw_logs.db"
```

**Impact:** If the DB path logic changes, all three must be updated. Divergence risk is high.

**Remediation:** Extract to a shared module (e.g., `distiller/config.py` or `distiller/paths.py`) and import from there.

---

#### H4. `load_dotenv()` called at module import time

**File:** `distiller/llm_providers.py` (line 18)

**Description:** `load_dotenv()` is called at module level, meaning it runs whenever the module is imported — even in tests, or when imported just for type checking.

```python
# Line 18 — module-level side effect
load_dotenv()
```

**Impact:** Side effect at import time. Tests may pick up unexpected environment variables. Makes the module harder to test in isolation.

**Remediation:** Move `load_dotenv()` into `create_llm_provider()` or a dedicated init function.

---

#### H5. `install_ollama()` downloads and executes scripts from the internet

**File:** `distiller/cli.py` (lines 145-178)

**Description:** The function downloads a shell script from `ollama.com` to `/tmp/` and executes it with `sh`. No integrity verification (checksum, signature). The script runs with the current user's full permissions.

```python
result = subprocess.run(
    ["curl", "-fsSL", "https://ollama.com/install.sh", "-o", "/tmp/ollama_install.sh"],
    capture_output=True
)
if result.returncode == 0:
    result = subprocess.run(["sh", "/tmp/ollama_install.sh"], capture_output=True)
```

**Impact:** Supply-chain attack vector. If the URL is compromised, arbitrary code runs on the user's machine. The downloaded script is not cleaned up.

**Remediation:** Remove auto-install functionality. Instead, detect absence and print clear manual installation instructions. If auto-install must stay, add checksum verification and cleanup of the temp file.

---

#### H6. Intermediate files written as unencrypted JSON to disk

**File:** `pipeline.py` (lines 94-99)

**Description:** The pipeline writes conversations (potentially containing PII) to disk as plain JSON files before the PII cleaning stage runs:
```python
sessions_path = output_path / "sessions.json"       # Contains raw PII
conversations_path = output_path / "conversations.json"  # Contains raw PII
cleaned_path = output_path / "cleaned.json"          # PII removed
```

These are cleaned up at line 229, but only if the pipeline completes successfully. A crash between stages 1-3 leaves PII on disk.

**Impact:** PII leakage if pipeline crashes mid-run. The `sessions.json` file contains full conversation content before any redaction.

**Remediation:** Use `tempfile.TemporaryDirectory()` for intermediate files so they are cleaned up even on crash. Or use in-memory processing between stages.

---

### MEDIUM

#### M1. Type annotation `any` (lowercase) is not a valid type

**File:** `scripts/clean_pii.py` (line 191)

**Description:**
```python
def clean_tool_input(tool_input: any, compiled: dict, stats: dict) -> any:
```
Lowercase `any` is a Python built-in function (same as `bool()`), not a type annotation. The correct type is `Any` from `typing`.

**Impact:** Type checkers (mypy, pyright) will flag this as an error. It does not provide the intended type flexibility.

**Remediation:** `from typing import Any` and use `Any` (capitalized).

---

#### M2. No input validation on CLI numeric options

**File:** `distiller/cli.py` (lines 300-301, 679-681)

**Description:** `--hour` accepts any integer, but valid values are 0-23. `--day` accepts any integer, but valid values are 1-7. No validation or `click.IntRange()` is used.

```python
@click.option("--hour", type=int, default=3, help="Hour for weekly cron (0-23, default: 3am)")
@click.option("--day", type=int, default=1, help="Day for weekly cron (1=Mon, 7=Sun, default: Monday)")
```

**Impact:** Invalid values (e.g., `--hour 99` or `--day 0`) are silently accepted and produce incorrect cron schedules.

**Remediation:** Use `type=click.IntRange(0, 23)` and `type=click.IntRange(1, 7)`.

---

#### M3. Weekday numbering inconsistency between CLI and launchd

**File:** `scripts/setup_schedule.py` (line 37, 64)

**Description:** The CLI uses 1=Monday through 7=Sunday. Launchd uses 0=Sunday through 6=Saturday. The cron function uses `weekday % 7` to convert (line 64), but the launchd plist template uses the value directly (line 37: `<integer>{weekday}</integer>`), which means:
- CLI `--day 1` (Monday) → launchd gets `1` → launchd interprets as Monday (correct by coincidence)
- CLI `--day 7` (Sunday) → launchd gets `7` → launchd interprets `7` as undefined/Sunday (undefined in Apple docs — 0 or 7 both mean Sunday)

The cron conversion `weekday % 7` maps: 1→1(Mon), 7→0(Sun) — correct. But the launchd path does no conversion at all.

**Impact:** Potential off-by-one on Sunday scheduling with launchd.

**Remediation:** Add explicit weekday conversion for launchd: `launchd_weekday = weekday % 7` (maps 1=Mon→1, 7=Sun→0).

---

#### M4. Database connections not using context managers

**Files:** `scripts/ingest.py`, `scripts/log_event.py`, `scripts/init_db.py`

**Description:** All database code uses manual `try/finally` with `conn.close()`:
```python
conn = sqlite3.connect(db_path)
try:
    ...
finally:
    conn.close()
```

**Impact:** Verbose and error-prone. Misses the opportunity to use `sqlite3.connect()` as a context manager which also handles transaction commit/rollback.

**Remediation:** Use `with sqlite3.connect(db_path) as conn:` for automatic commit on success, rollback on exception.

---

#### M5. `log_tool_call()` opens two separate database connections

**File:** `scripts/log_event.py` (lines 162-175, 178-194)

**Description:** When `turn_id` is not provided, the function opens a connection to look up the last assistant turn, closes it, then opens a new connection to insert the tool call. This creates a TOCTOU race condition.

**Impact:** In concurrent usage, another turn could be inserted between the lookup and the insert, causing the tool call to be associated with the wrong turn.

**Remediation:** Use a single connection for both the lookup and the insert.

---

#### M6. Missing `__init__.py` in `scripts/` package

**File:** `scripts/` directory

**Description:** `pyproject.toml` declares `scripts` as a wheel package (`packages = ["distiller", "scripts"]`), but there is no `scripts/__init__.py`. Additionally, `pipeline.py` imports from `scripts.*` as a package.

**Impact:** May work in development mode but will fail in installed package mode on some Python versions and packaging tools.

**Remediation:** Add an empty `scripts/__init__.py`.

---

#### M7. `sessions_path` not cleaned up on successful run

**File:** `pipeline.py` (line 229)

**Description:** The cleanup list at line 229 does not include `sessions_path`:
```python
for intermediate in [conversations_path, cleaned_path, scored_path, redaction_log_path]:
    if intermediate.exists():
        intermediate.unlink()
```
`sessions_path` (which contains raw session data with potential PII) is left on disk.

**Impact:** Raw session data persists in the output directory after pipeline completion.

**Remediation:** Add `sessions_path` to the cleanup list.

---

#### M8. `OpenAI` set to `None` on import failure — no type narrowing

**File:** `distiller/llm_providers.py` (lines 20-23)

**Description:**
```python
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
```
Later, line 40 checks `if OpenAI is None`, but `OpenAI` is typed as `None` in the except branch, making type checkers unable to narrow the type after the check.

**Impact:** Type checking is broken for the `OpenRouterProvider` class.

**Remediation:** Use `TYPE_CHECKING` guard or declare the type explicitly:
```python
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from openai import OpenAI
```

---

#### M9. Tool ID mapping collision in `convert_turn_to_messages()`

**File:** `scripts/export_chatml.py` (lines 84-89)

**Description:** Tool IDs are mapped by tool name:
```python
tool_id_map = {}  # Map tool name to ID for results
for tc in tool_calls:
    tool_id = generate_tool_call_id()
    tool_name = tc.get("name", "unknown")
    tool_id_map[tool_name] = tool_id  # Overwrites if same tool called twice
```

If the same tool (e.g., `Read`) is called multiple times in one turn, only the last call's ID is stored. All results for that tool name will reference the wrong ID.

**Impact:** ChatML output has incorrect `tool_call_id` references when the same tool is used multiple times in a single turn (common for `Read`, `Grep`, `Bash`).

**Remediation:** Use a list or index-based mapping instead of name-based mapping. Or match tool results to calls by order/index rather than by name.

---

#### M10. `run_pipeline()` in `cli.py` uses hardcoded `.venv/bin/python`

**File:** `distiller/cli.py` (lines 248, 258, 364)

**Description:** Multiple subprocess calls hardcode the path to `.venv/bin/python`:
```python
str(root / ".venv" / "bin" / "python"),
```

**Impact:** Fails if the venv is in a different location, or on Windows (`Scripts/python.exe`), or if running without a venv.

**Remediation:** Use `sys.executable` to get the current Python interpreter path, which works regardless of venv location or platform.

---

### LOW

#### L1. Unused import: `requests` in `score_quality.py`

**File:** `scripts/score_quality.py` (line 32)

**Description:** `import requests` is never used in this file (HTTP calls go through `LLMProvider`).

**Impact:** Unnecessary dependency load.

**Remediation:** Remove the import.

---

#### L2. Unused import: `re` in `ingest.py`

**File:** `scripts/ingest.py` (line 17)

**Description:** `import re` is declared but never used.

**Impact:** Minor — unnecessary import.

**Remediation:** Remove the import.

---

#### L3. Hardcoded default config path `/app/config/pii_patterns.yaml`

**File:** `scripts/clean_pii.py` (line 296)

**Description:**
```python
default=Path("/app/config/pii_patterns.yaml"),
```
This looks like a Docker container path, not appropriate for local development.

**Impact:** The default only works inside a Docker container. Local users must always specify `--config`.

**Remediation:** Default to a path relative to the project root, consistent with how other scripts resolve paths.

---

#### L4. `format_ago()` does not handle future timestamps

**File:** `distiller/cli.py` (line 70)

**Description:** If `timestamp` is in the future (clock skew, timezone issues), `delta` is negative, and the function returns "just now" (since `-N < 60` is true).

**Impact:** Minor UX issue — misleading output on clock skew.

**Remediation:** Add a guard: `if delta < 0: return "in the future"`.

---

#### L5. `start_ollama()` launches orphan process

**File:** `distiller/cli.py` (lines 184-188)

**Description:** `Popen` with `start_new_session=True` and no tracking. The process reference is immediately discarded.

**Impact:** If the CLI exits abnormally, the Ollama server process is orphaned. No way to track or stop it later.

**Remediation:** Store the PID or note that Ollama manages its own lifecycle. Consider documenting that the user should stop Ollama manually.

---

#### L6. Version string duplicated

**Files:** `distiller/__init__.py` (line 3), `distiller/cli.py` (line 283)

**Description:** Version `"0.1.0"` appears both in `__init__.__version__` and as a hardcoded string in `@click.version_option(version="0.1.0")`.

**Impact:** Version drift between the two locations.

**Remediation:** Import and use `distiller.__version__`:
```python
from distiller import __version__
@click.version_option(version=__version__, prog_name="distiller")
```

---

#### L7. `pipeline.py` mixes `print()` and structured logging

**File:** `pipeline.py` (throughout)

**Description:** All progress reporting uses `print()` directly. No `logging` module usage. No log levels. The `--json` flag exists but only applies to the final output.

**Impact:** Cannot control verbosity. Cannot redirect pipeline logs separately from data output.

**Remediation:** Replace `print()` calls with `logging.info()` / `logging.debug()`. Configure log level via CLI flag.

---

#### L8. `export_tiered_datasets()` re-reads and re-parses the input file three times

**File:** `scripts/export_chatml.py` (lines 410-423)

**Description:** Each tier calls `export_to_chatml()` independently, which each reads and parses the full JSON input file.

**Impact:** 3x I/O and parsing overhead for tiered export.

**Remediation:** Read and parse the input once, then pass the data structure to each tier's export function.

---

#### L9. `decode_project_path()` is lossy

**File:** `scripts/ingest.py` (lines 58-68)

**Description:** The function replaces ALL hyphens with slashes:
```python
return "/" + encoded[1:].replace("-", "/")
```
A project path like `/Users/tyler/my-project` would be encoded as `-Users-tyler-my-project` and decoded as `/Users/tyler/my/project` — incorrect.

**Impact:** Projects with hyphens in their name will have incorrect decoded paths.

**Remediation:** This appears to be a Claude Code encoding limitation. Document this known limitation. Consider using the actual `project_path` from session metadata (which is available in `parse_session_file()`) instead of decoding from directory names.

---

#### L10. No `py.typed` marker

**File:** (missing)

**Description:** The package does not include a `py.typed` marker file, meaning type checkers will not analyze it as a typed package.

**Impact:** Downstream consumers cannot benefit from type checking against this package's API.

**Remediation:** Add an empty `distiller/py.typed` file and include it in the package data.

---

## Positive Observations

1. **Clean pipeline architecture.** The five-stage pipeline (ingest → parse → clean → score → export) has clear data flow and each stage is independently testable.

2. **Idempotent ingestion.** `ingest_session_file()` checks for existing sessions before inserting, making re-runs safe.

3. **Well-structured CLI.** Good use of Click with subcommands, help text, `\b` formatting, and confirmation prompts on destructive operations (`reprocess`).

4. **Dataclasses for structured data.** `IngestStats` and `HeuristicScores` use `@dataclass` with sensible defaults and `to_dict()` methods.

5. **Storage abstraction.** The `StorageAdapter` ABC with `LocalStorage` and `S3Storage` implementations is a clean abstraction with lazy initialization of the S3 client.

6. **Redaction logging (counts only).** The PII cleaning module logs what it found without logging the actual sensitive values — privacy-respecting design.

7. **Graceful degradation.** LLM scoring falls back to heuristic-only when the provider fails. BAML falls back to manual JSON parsing.

8. **Rich terminal output.** Good use of `rich` for tables, panels, and styled output in the CLI.

---

## Prioritized Remediation Roadmap

### Phase 1: Safety (1-2 days)
1. **C1** — Replace all bare `except:` with specific exception types
2. **H5** — Remove or secure auto-install of Ollama
3. **H6** — Use `tempfile.TemporaryDirectory()` for intermediate pipeline files
4. **M7** — Add `sessions_path` to cleanup list

### Phase 2: Correctness (1-2 days)
5. **C2** — Fix `asyncio.run()` collision risk in BAML scoring
6. **M9** — Fix tool ID collision in ChatML export
7. **M3** — Fix weekday numbering for launchd
8. **H1** — Rename `bytes` parameter in `format_size()`
9. **L9** — Document or fix lossy `decode_project_path()`

### Phase 3: Code Quality (2-3 days)
10. **H3** — Extract shared `get_db_path()` to common module
11. **H2** — Remove `sys.path.insert()` hack, use proper package imports
12. **H4** — Move `load_dotenv()` out of module-level scope
13. **M4** — Convert DB code to context managers
14. **M5** — Fix double-connection in `log_tool_call()`
15. **M1** — Fix `any` → `Any` type annotation
16. **M10** — Replace hardcoded `.venv/bin/python` with `sys.executable`

### Phase 4: Polish (1-2 days)
17. **L1, L2** — Remove unused imports
18. **L3** — Fix hardcoded Docker path default
19. **L6** — Deduplicate version string
20. **L7** — Introduce `logging` module
21. **L8** — Optimize tiered export to read input once
22. **M2** — Add `click.IntRange()` validation
23. **M6** — Add `scripts/__init__.py`
24. **L10** — Add `py.typed` marker
