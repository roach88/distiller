# Architecture Review: Distiller

**Reviewer:** Architecture Strategist  
**Date:** 2026-04-10  
**Scope:** Full source code review -- module boundaries, layering, extension points, dependency flow  
**Verdict:** Functional but structurally fragile. The project works as a single-developer tool but has several architectural issues that will impede extensibility, testability, and maintainability as it grows.

---

## Executive Summary

Distiller is a well-conceived Python CLI pipeline that extracts training data from Claude Code sessions through five sequential stages: ingest, parse, clean PII, score quality, and export ChatML. The pipeline's linear data flow is clean and conceptually sound. However, the architecture suffers from three systemic problems: (1) the CLI orchestrates the pipeline by shelling out to subprocess calls rather than calling Python functions directly, creating a dual-invocation pattern where `pipeline.py` reimplements orchestration alongside `cli.py`; (2) configuration and path resolution are duplicated across at least four modules with no shared configuration object; and (3) the `scripts/` package lacks an `__init__.py` yet is listed as a wheel target, creating an import fragility that only works by accident of the current directory layout.

---

## Findings

### CRITICAL

#### C1. Dual Orchestration -- CLI shells out to pipeline.py which reimplements orchestration

**Files:** `distiller/cli.py` (lines 231-279), `pipeline.py` (lines 50-257)  
**Description:** `cli.py:run_pipeline()` constructs a `subprocess.run()` command to invoke `pipeline.py` as a separate process. Meanwhile, `pipeline.py:run_pipeline()` contains the actual pipeline logic as importable Python functions. The CLI never imports `pipeline.run_pipeline()` directly -- it launches an entirely new Python interpreter.  
**Impact:**  
- Two separate entry points that can drift out of sync (CLI flags vs pipeline.py argparse flags).  
- Error reporting is lost -- subprocess exit codes are the only signal; exceptions, tracebacks, and structured results are discarded.  
- Testing the CLI requires process-level integration tests rather than unit tests.  
- Performance cost of spawning a new Python process and reimporting all modules.  
**Remediation:** Have `cli.py` import and call `pipeline.run_pipeline()` directly. The subprocess pattern was likely chosen to isolate the venv Python, but since the CLI is installed *in* the venv via `[project.scripts]`, this isolation is unnecessary.

#### C2. `scripts/` has no `__init__.py` but is declared as a wheel package

**File:** `pyproject.toml` (line 39)  
**Description:** `packages = ["distiller", "scripts"]` in `[tool.hatch.build.targets.wheel]` declares `scripts/` as a package, but there is no `scripts/__init__.py`. This means:  
- `from scripts.ingest import ...` works only because of implicit namespace packages (PEP 420), which is fragile and can break with certain build tools or editable installs.  
- `pipeline.py` imports from `scripts.*` at module level (line 26-31), coupling the top-level orchestrator to a directory that looks like loose scripts but is actually a package.  
**Impact:** Wheel builds may silently exclude the scripts directory. IDE support, type checking, and refactoring tools may not recognize `scripts/` as a proper package.  
**Remediation:** Either add `scripts/__init__.py` or (better) move pipeline stage modules into `distiller/stages/` as a proper sub-package with `__init__.py`.

---

### HIGH

#### H1. Path/config resolution duplicated across 4+ modules

**Files:** `distiller/cli.py` (lines 32-57), `scripts/ingest.py` (lines 45-55), `scripts/log_event.py` (lines 22-32), `scripts/init_db.py` (lines 17-29), `distiller/llm_providers.py` (lines 138-149)  
**Description:** `get_project_root()`, `get_db_path()`, and config path resolution are independently reimplemented in at least five modules. Each uses `Path(__file__).parent.parent` with slightly different variable names and no shared source of truth. The `DISTILLER_DB_PATH` environment override is checked in three places.  
**Impact:** If the directory structure changes, every module must be updated. Inconsistencies are inevitable (e.g., `cli.py` calls it `get_distiller_root()` while `ingest.py` calls it `get_project_root()`).  
**Remediation:** Create a single `distiller/config.py` module that owns all path resolution, config loading, and environment variable handling. All other modules import from it.

#### H2. Inter-stage data coupling via temporary JSON files

**Files:** `pipeline.py` (lines 93-98)  
**Description:** Pipeline stages communicate exclusively through JSON files written to disk (`sessions.json`, `conversations.json`, `cleaned.json`, `scored.json`). Each stage reads the previous file, processes it, and writes a new one.  
**Impact:**  
- For large datasets, this means the entire corpus is serialized/deserialized 4 times, with full `indent=2` pretty-printing (doubling file sizes).  
- No streaming -- each stage must complete fully before the next begins.  
- Intermediate files are "cleaned up" at the end (line 229-231), but if the pipeline crashes mid-run, orphaned multi-MB JSON files remain.  
**Remediation:**  
- Short term: Remove `indent=2` from intermediate file writes (saves ~50% disk and time).  
- Medium term: Allow stages to accept and return Python objects directly when called in-process, falling back to file I/O only for CLI invocations.  
- Long term: Consider a streaming/generator architecture where conversations flow through the pipeline one at a time.

#### H3. LLM scoring uses `asyncio.run()` inside a synchronous loop

**File:** `scripts/score_quality.py` (line 396)  
**Description:** `score_with_llm_judge()` calls `asyncio.run(baml_client.JudgeConversation(...))` inside what is a synchronous `for` loop over all conversations (line 484). This creates and tears down an event loop per conversation.  
**Impact:**  
- Cannot batch or parallelize LLM calls.  
- If called from an already-running async context (e.g., a future web UI), `asyncio.run()` will raise `RuntimeError`.  
- Performance: each conversation is scored sequentially with full event loop overhead.  
**Remediation:** Make `score_conversations()` async, or use `asyncio.run()` once at the top level wrapping a batch of concurrent scoring tasks.

#### H4. Environment variable side effects in pipeline orchestration

**File:** `pipeline.py` (lines 152-156), `scripts/score_quality.py` (lines 607-611)  
**Description:** Both `pipeline.py` and `score_quality.py` set `os.environ` variables (`OPENROUTER_MODEL`, `OPENROUTER_BASE_URL`, etc.) as a way to configure BAML. This is a global side effect that persists for the lifetime of the process.  
**Impact:**  
- Running multiple pipelines in the same process with different configs would cause silent conflicts.  
- The same env-setting code is duplicated in two places.  
- Makes testing difficult -- tests must carefully restore environment state.  
**Remediation:** Centralize env-var configuration in one place. Consider passing config explicitly through function parameters rather than using environment variables as an implicit communication channel.

---

### MEDIUM

#### M1. `setup.sh` conflicts with `pyproject.toml` entry point

**File:** `setup.sh` (lines 51-57)  
**Description:** `setup.sh` creates shell aliases (`distiller`, `distiller-run`, etc.) that point directly to `pipeline.py`, bypassing the Click CLI in `distiller/cli.py`. The `pyproject.toml` defines a proper entry point `distiller = "distiller.cli:main"`. Two competing installation mechanisms exist.  
**Impact:** Users following different setup paths get different behavior. The shell alias `distiller` calls `pipeline.py` directly, while `pip install` creates a `distiller` command that invokes the Click CLI. This is confusing and means `setup.sh` users miss all CLI subcommands (init, status, paths, cron).  
**Remediation:** Deprecate `setup.sh` aliases or update them to use the installed CLI entry point.

#### M2. Dockerfile installs only `pyyaml`, ignoring `pyproject.toml` dependencies

**File:** `Dockerfile` (line 10)  
**Description:** The Dockerfile runs `pip install --no-cache-dir pyyaml` instead of installing from `pyproject.toml`. This means the container is missing `click`, `rich`, `openai`, `requests`, `python-dotenv`, and `baml-py`.  
**Impact:** The container image cannot run the CLI or LLM scoring. It appears to be designed only for the `components/*.yaml` container pipeline (ingest/parse/clean), but even `clean_pii.py` imports `yaml` which is the only dependency installed.  
**Remediation:** Use `pip install .` or `pip install -e .` in the Dockerfile, or at minimum install all dependencies needed by the scripts that will run inside the container.

#### M3. Database schema has unused tables

**File:** `schema/raw_logs.sql` (lines 56-76)  
**Description:** `feedback_signals` and `task_completions` tables are defined in the schema and verified during init, but no pipeline stage reads or writes to them. There is no code anywhere that populates these tables.  
**Impact:** Dead schema increases cognitive load. Future developers may wonder if they are missing functionality or if these tables are in use somewhere.  
**Remediation:** Either implement the feedback signal extraction (which would be valuable for scoring), or remove the tables from the schema with a comment noting they are planned for a future version.

#### M4. Bare `except:` clauses suppress errors silently

**Files:** `distiller/cli.py` (lines 117, 142, 377, 527, 766), `scripts/storage.py` (line 133)  
**Description:** Multiple bare `except:` clauses catch and silently discard all exceptions. For example, `check_ollama_running()` catches any exception during the HTTP check, `get_ollama_models()` returns `[]` on any error, and `S3Storage.exists()` catches everything.  
**Impact:** Real errors (network issues, permission problems, malformed data) are silently swallowed, making debugging extremely difficult.  
**Remediation:** Use specific exception types. At minimum, catch `Exception` instead of bare `except:` to avoid catching `SystemExit` and `KeyboardInterrupt`. Add logging for suppressed errors.

#### M5. `sys.path.insert` hack in score_quality.py

**File:** `scripts/score_quality.py` (line 34)  
**Description:** `sys.path.insert(0, str(Path(__file__).parent.parent))` is used to make `from distiller.llm_providers import ...` work when running the script directly.  
**Impact:** Fragile path manipulation that breaks if the file is moved. Unnecessary if the package is properly installed (`pip install -e .`).  
**Remediation:** Remove the sys.path hack. Ensure scripts are always run via the installed package or proper module invocation (`python -m scripts.score_quality`).

#### M6. Version string duplicated

**Files:** `distiller/__init__.py` (line 3), `distiller/cli.py` (line 283)  
**Description:** Version "0.1.0" appears in both `__init__.py` and as a hardcoded string in `@click.version_option(version="0.1.0")`.  
**Impact:** Version updates must be made in two places.  
**Remediation:** `@click.version_option(version=distiller.__version__)`.

#### M7. `pipeline.py` lives at project root instead of inside the package

**File:** `pipeline.py`  
**Description:** The core pipeline orchestration lives at the project root rather than inside `distiller/`. This creates confusion about what is a "script" vs what is the "package."  
**Impact:** The module cannot be imported cleanly as `distiller.pipeline`. It forces the subprocess pattern in `cli.py`.  
**Remediation:** Move to `distiller/pipeline.py` and update imports.

---

### LOW

#### L1. Component YAML files appear unused

**Files:** `components/ingest.yaml`, `components/parse.yaml`, `components/clean_pii.yaml`  
**Description:** These define a container-based pipeline spec (resembling Kubeflow or a similar system), but nothing in the codebase references or loads them.  
**Impact:** Dead configuration files that increase maintenance burden.  
**Remediation:** Either implement the container orchestration or document these as aspirational specs for a future version.

#### L2. Hook shell script uses system `python3` instead of venv Python

**File:** `hooks/log_interaction.sh` (lines 34-40)  
**Description:** The hook calls `python3` from the system PATH rather than `$DISTILLER_ROOT/.venv/bin/python`. This means the script runs with whatever Python is first in PATH, which may lack required packages.  
**Impact:** Hook may fail silently if system Python lacks `yaml`, `sqlite3`, or other dependencies.  
**Remediation:** Use `"$DISTILLER_ROOT/.venv/bin/python"` instead of `python3`.

#### L3. `format_size` parameter shadows built-in

**File:** `distiller/cli.py` (line 61)  
**Description:** The function parameter is named `bytes`, shadowing the Python built-in `bytes` type.  
**Impact:** Minor -- within this function, `bytes()` cannot be used. No current bug, but poor practice.  
**Remediation:** Rename parameter to `size_bytes` or `num_bytes`.

#### L4. JUDGE_PROMPT duplicated between BAML and Python

**Files:** `scripts/score_quality.py` (lines 299-315), `baml_src/functions.baml` (lines 7-23)  
**Description:** The LLM judge prompt exists in two places -- the Python fallback and the BAML function. They are similar but not identical.  
**Impact:** Changes to scoring criteria must be made in two places.  
**Remediation:** Remove the Python fallback prompt and rely solely on BAML, or extract the prompt text to a shared config file.

#### L5. No retry or rate limiting for LLM API calls

**Files:** `distiller/llm_providers.py` (lines 68-93), `scripts/score_quality.py` (lines 378-444)  
**Description:** LLM API calls have no retry logic, exponential backoff, or rate limiting. A single timeout or 429 response fails the entire conversation's scoring.  
**Impact:** Unreliable scoring when processing large batches, especially with rate-limited API providers.  
**Remediation:** Add retry with exponential backoff (e.g., using `tenacity` or a simple retry loop with backoff).

#### L6. `install_ollama()` runs arbitrary shell scripts from the internet

**File:** `distiller/cli.py` (lines 146-178)  
**Description:** Downloads and executes `https://ollama.com/install.sh` without verification.  
**Impact:** Security risk, though this is a common installation pattern. The function is only called during `distiller init` with user interaction.  
**Remediation:** Document the security implications. Consider prompting the user before downloading.

---

## Positive Observations

1. **Clean pipeline stages.** Each stage (ingest, parse, clean_pii, score, export) has a well-defined responsibility with clear input/output contracts. The separation of concerns within the pipeline logic itself is solid.

2. **Idempotent ingestion.** `ingest.py` checks for existing sessions before insertion (`session_exists()`), making the backfill safe to run repeatedly. The incremental mode using `last_run_timestamp` is well-designed.

3. **Flexible LLM provider abstraction.** The `LLMProvider` base class with `OpenRouterProvider` and `OllamaProvider` implementations is clean. The factory function `create_llm_provider()` driven by YAML config is a good pattern.

4. **BAML integration for structured outputs.** Using BAML for guaranteed JSON parsing from LLM responses is a pragmatic solution to the fragile regex-based JSON extraction problem, with a sensible fallback path.

5. **Quality tiered export.** The `export_tiered_datasets()` function that produces separate high/good/diverse quality JSONL files is a thoughtful feature for downstream fine-tuning workflows.

6. **Storage adapter pattern.** `StorageAdapter` ABC with `LocalStorage` and `S3Storage` implementations follows the strategy pattern correctly. Lazy boto3 import for S3 avoids forcing the dependency on local-only users.

7. **PII redaction is well-structured.** The YAML-driven pattern configuration with separate detection patterns, replacements, and redaction labels is extensible and maintainable. System noise stripping is a nice touch.

8. **Schema design.** The SQLite schema is well-normalized with appropriate foreign keys, indexes, and constraints. The `ON DELETE CASCADE` ensures referential integrity during cleanup.

9. **Cross-platform scheduling.** Supporting both macOS launchd and Linux cron with clean abstractions in `setup_schedule.py` shows good systems thinking.

---

## Prioritized Remediation Roadmap

### Phase 1: Structural Integrity (Immediate)

1. **Add `scripts/__init__.py`** (C2) -- One-line fix that prevents import breakage.
2. **Create `distiller/config.py`** (H1) -- Centralize all path resolution, db path, config loading. All other modules import from here.
3. **Fix bare `except:` clauses** (M4) -- Change to `except Exception:` with logging. Quick grep-and-replace.
4. **Fix version duplication** (M6) -- Import `__version__` in cli.py.

### Phase 2: Eliminate Subprocess Orchestration (Short-term)

5. **Move `pipeline.py` into `distiller/pipeline.py`** (M7, C1) -- Move the file, update imports.
6. **Have CLI call `pipeline.run_pipeline()` directly** (C1) -- Remove subprocess invocation. This is the single highest-impact change for code quality.
7. **Remove `sys.path.insert` hack** (M5) -- Unnecessary after proper packaging.
8. **Deprecate `setup.sh` aliases** (M1) -- Update to reference installed CLI.

### Phase 3: Data Flow Improvement (Medium-term)

9. **Remove `indent=2` from intermediate JSON writes** (H2) -- Simple performance win.
10. **Add in-process data passing option** (H2) -- Stages return Python dicts when called programmatically, write JSON only for CLI standalone use.
11. **Fix async scoring** (H3) -- Wrap scoring loop in `asyncio.run()` once with concurrent tasks.
12. **Centralize env-var configuration** (H4) -- Set env vars once in config module, not in pipeline.py and score_quality.py.

### Phase 4: Polish (Longer-term)

13. **Fix Dockerfile** (M2) -- Install all dependencies.
14. **Add retry logic to LLM calls** (L5).
15. **Implement or remove `feedback_signals`/`task_completions` tables** (M3).
16. **Remove or document component YAMLs** (L1).
17. **Fix hook to use venv Python** (L2).
18. **Consolidate judge prompt** (L4).

---

## Dependency Flow Diagram

```
User
  |
  v
distiller/cli.py (Click CLI)
  |
  | subprocess.run()  <-- PROBLEM: should be direct import
  v
pipeline.py (orchestrator)
  |
  |-- scripts/ingest.py     (Stage 0-1: backfill + DB export)
  |     |-- data/raw_logs.db (SQLite via schema/raw_logs.sql)
  |
  |-- scripts/parse.py      (Stage 2: structure conversations)
  |
  |-- scripts/clean_pii.py  (Stage 3: PII redaction)
  |     |-- config/pii_patterns.yaml
  |
  |-- scripts/score_quality.py (Stage 4: quality scoring)
  |     |-- distiller/llm_providers.py
  |     |     |-- config/scoring.yaml
  |     |-- baml_client (generated from baml_src/)
  |
  |-- scripts/export_chatml.py (Stage 5: ChatML export)
  |
  |-- scripts/storage.py    (Stage 6: S3 upload)
  
hooks/log_interaction.sh --> scripts/log_event.py --> data/raw_logs.db
scripts/setup_schedule.py --> cron/launchd
scripts/init_db.py --> schema/raw_logs.sql --> data/raw_logs.db
```

---

## Module Boundary Assessment

| Boundary | Clean? | Notes |
|----------|--------|-------|
| CLI -> Pipeline | No | Subprocess wall instead of import |
| Pipeline -> Stages | Mostly | Clean function calls, but file I/O coupling |
| Stages -> Config | No | Each stage resolves its own paths |
| Stages -> DB | OK | Direct sqlite3, no ORM (appropriate for scope) |
| LLM Providers | Yes | Clean abstraction with factory |
| Storage Adapters | Yes | Proper ABC with strategy pattern |
| BAML -> Scoring | OK | Good structured output, but async mismatch |
| Hook -> DB | OK | Shell -> Python -> SQLite, appropriately simple |

---

*Report generated by Architecture Strategist agent, 2026-04-10*
