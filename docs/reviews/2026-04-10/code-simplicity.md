# Code Simplicity Review -- Distiller

**Date:** 2026-04-10
**Reviewer:** Claude Opus 4.6 (code-simplicity-reviewer agent)
**Scope:** All source files (excluding .venv/ and tests/)

---

## Executive Summary

Distiller is a well-structured pipeline tool with clear separation of concerns across its five stages (ingest, parse, clean, score, export). The core pipeline logic is appropriate for the problem. However, the codebase carries **significant dead code** (entire files and database tables that nothing reads or writes), **two parallel setup/installation paths** that overlap and confuse, and a **BAML dependency** that adds a heavy abstraction layer for structured JSON parsing that could be replaced with 10 lines of code. The biggest wins come from removing what isn't used rather than rewriting what is.

---

## Findings

### CRITICAL

#### C1. Dead database tables: `feedback_signals` and `task_completions`

- **Files:** `/schema/raw_logs.sql` (lines 56-75), `/scripts/init_db.py` (lines 66-68)
- **Description:** Two database tables (`feedback_signals`, `task_completions`) are defined in the schema, verified during init, and indexed -- but **no Python code anywhere writes to or reads from them**. The only references outside the schema and init verification are in test files that test the schema itself.
- **Impact:** These tables add cognitive load for anyone reading the schema, suggest features that don't exist, and create false expectations. The 8 indexes on these tables slow down database writes for zero benefit.
- **Remediation:** Remove both tables and their indexes from `schema/raw_logs.sql`. Remove verification of these tables from `init_db.py`. If they represent future plans, track them as issues instead of shipping dead schema.

#### C2. `scripts/log_event.py` is entirely dead code (196 lines)

- **File:** `/scripts/log_event.py` (entire file, 263 lines)
- **Description:** This script is designed to be called from a Claude Code hook (`echo '...' | python scripts/log_event.py`), but no hook configuration exists in the project. No other Python file imports from it. No shell script calls it. The pipeline (`pipeline.py`) uses `ingest.py` backfill instead of real-time event logging. It is a complete dead code path.
- **Impact:** 263 lines of untested-in-production code that misleads readers into thinking real-time logging is operational. It duplicates database write logic from `ingest.py`.
- **Remediation:** Delete `log_event.py`. If real-time hook support is planned, implement it when needed (YAGNI).

---

### HIGH

#### H1. BAML adds a heavy dependency for trivial structured output parsing

- **Files:** `baml_src/*.baml` (3 files), `baml_client/` (14 generated files), `pyproject.toml` (line 13), `scripts/score_quality.py` (lines 38-43, 389-416)
- **Description:** BAML is a framework for guaranteed structured LLM outputs. Here it wraps a single function (`JudgeConversation`) that returns 4 integers and a string. The fallback path (lines 418-444 of `score_quality.py`) already handles this with regex JSON extraction in ~25 lines. The BAML dependency adds 14 auto-generated Python files, requires `baml-py>=0.50.0` as a core dependency, introduces `asyncio.run()` in sync code, and creates a second code path for the same operation.
- **Impact:** Heavyweight dependency for a simple task. Two code paths (BAML + fallback) that must both be maintained and can produce subtly different results. The `asyncio.run()` call will crash if called from within an existing event loop.
- **Remediation:** Remove BAML entirely. The fallback JSON parsing path is sufficient. If stricter validation is desired, use Pydantic with a 5-line model class instead.

#### H2. Two parallel setup/installation systems that overlap

- **Files:** `setup.sh`, `distiller/cli.py` (`init` command), `pyproject.toml` (`[project.scripts]`)
- **Description:** There are three ways to set up Distiller:
  1. `setup.sh` -- creates venv, installs deps via pip (not the package itself), adds shell aliases
  2. `distiller init` -- CLI command that sets up DB, imports sessions, installs Ollama, creates cron
  3. `pip install -e .` / `uv pip install -e .` -- installs the package with `distiller` entrypoint

  `setup.sh` creates shell aliases that bypass the CLI entrypoint entirely (`alias distiller="$DISTILLER_HOME/.venv/bin/python $DISTILLER_HOME/pipeline.py"`), so users who run `setup.sh` get a different `distiller` command than users who install via pip. The `setup.sh` also doesn't install the package's own dependencies from `pyproject.toml` -- it manually lists `pyyaml requests boto3` while the project requires `click rich openai python-dotenv baml-py`.
- **Impact:** User confusion about which setup path to use. Shell alias `distiller` shadows the pip-installed `distiller` entry point. Incomplete dependency installation via `setup.sh`.
- **Remediation:** Remove `setup.sh`. The README already instructs users to use `uv pip install -e .` + `distiller init`. One path is enough.

#### H3. `StorageAdapter` ABC with unused methods

- **File:** `/scripts/storage.py`
- **Description:** `StorageAdapter` defines 4 abstract methods: `save`, `list_files`, `load`, `exists`. Only `save` is ever called by the pipeline. `LocalStorage` is never instantiated anywhere in the codebase (the pipeline writes files directly; S3 upload goes through `S3Storage`). The ABC and `LocalStorage` are dead abstractions.
- **Impact:** Over-engineering. Readers expect `list_files`, `load`, `exists` are important interfaces. Maintaining two storage implementations when only `S3Storage.save` is used from outside.
- **Remediation:** Reduce `storage.py` to just `S3Storage` with a `save` method and the `get_machine_id` utility. Or even simpler: inline the S3 upload into pipeline.py since it's ~5 lines of boto3.

---

### MEDIUM

#### M1. Scoring config YAML has unused `scoring` section

- **File:** `/config/scoring.yaml` (lines 45-53)
- **Description:** The `scoring` section defines `temperature`, `max_tokens`, and `timeout`, but no Python code reads `config['scoring']`. Both `OpenRouterProvider` and `OllamaProvider` hardcode these values (temperature=0.1, max_tokens=500/256, timeout=30/120). The BAML config also hardcodes them.
- **Impact:** Users who edit these config values will see no effect. False configurability.
- **Remediation:** Either read these values from config in the providers, or remove the `scoring` section from the YAML with a comment explaining they're hardcoded.

#### M2. `include_thinking` parameter threaded everywhere but does nothing

- **File:** `/scripts/export_chatml.py` (lines 52, 75-79, 144, 216, 345, 466)
- **Description:** The `include_thinking` parameter is accepted by `convert_turn_to_messages`, `convert_conversation`, `export_to_chatml`, `export_tiered_datasets`, and the CLI. But the actual implementation (lines 75-79) is a no-op: `if not include_thinking: pass`. The parameter is threaded through 6 function signatures doing nothing.
- **Impact:** Dead feature flag polluting function signatures. Users who pass `--include-thinking` get no behavioral change.
- **Remediation:** Remove the parameter from all signatures and the CLI flag. Implement it when actual `<think>` tag extraction is needed.

#### M3. `next_turn` parameter accepted but never used

- **File:** `/scripts/export_chatml.py` (lines 53, 173, 177)
- **Description:** `convert_turn_to_messages` accepts `next_turn` parameter and the caller computes it, but the function body never references it.
- **Impact:** Unnecessary computation and parameter plumbing.
- **Remediation:** Remove the `next_turn` parameter and the computation at line 173.

#### M4. Pipeline writes `sessions.json` intermediate file but never cleans it up

- **File:** `/pipeline.py` (lines 94, 127, 229)
- **Description:** The pipeline writes `sessions.json` (line 127) and cleans up `conversations.json`, `cleaned.json`, `scored.json`, and `redaction_log.json` (line 229), but `sessions_path` is missing from the cleanup list.
- **Impact:** Stale intermediate file left in output directory. Contains all session data from the database, potentially large.
- **Remediation:** Add `sessions_path` to the cleanup list at line 229.

#### M5. Unused imports

- **File:** `/scripts/ingest.py` (line 17): `import re` -- never used
- **File:** `/scripts/score_quality.py` (line 31): `import requests` -- never used (all HTTP is delegated to providers)
- **Impact:** Minor. Misleading about dependencies.
- **Remediation:** Remove both imports.

#### M6. Duplicated `get_db_path()` and `get_project_root()` across 3 files

- **Files:** `/scripts/ingest.py` (lines 45-55), `/scripts/log_event.py` (lines 24-33), `/scripts/init_db.py` (lines 18-29)
- **Description:** Three files independently define `get_project_root()` and `get_db_path()` with identical logic. `cli.py` has its own `get_distiller_root()` and `get_db_path()` variants.
- **Impact:** Maintenance burden. Changes to DB path logic must be replicated in 4 places.
- **Remediation:** Consolidate into a single `distiller/paths.py` module imported by all.

#### M7. `Dockerfile` installs only `pyyaml` despite project requiring 7 dependencies

- **File:** `/Dockerfile` (line 10)
- **Description:** `RUN pip install --no-cache-dir pyyaml` only installs one of the project's 7 dependencies. The component YAML files reference this Docker image but it won't work for scoring (needs `openai`, `requests`) or CLI operations (needs `click`, `rich`).
- **Impact:** Docker-based pipeline execution is broken.
- **Remediation:** Change to `pip install --no-cache-dir .` to install the package properly, or at minimum install all required dependencies.

---

### LOW

#### L1. `cli.py` Ollama management code is ~100 lines for an optional feature

- **File:** `/distiller/cli.py` (lines 107-228)
- **Description:** Functions `check_ollama_installed`, `check_ollama_running`, `get_ollama_models`, `install_ollama`, `start_ollama`, `ensure_ollama_ready` total ~120 lines. `get_ollama_models()` is never called anywhere. `install_ollama()` is only called during `init`. This is a lot of code for managing a dependency that the config now routes through OpenRouter by default.
- **Impact:** Moderate code volume for a secondary feature. The default config uses OpenRouter, not Ollama.
- **Remediation:** Consider removing auto-install (`install_ollama`) and auto-start (`start_ollama`). A simpler approach: check if Ollama is available, print instructions if not, move on. Remove `get_ollama_models()`.

#### L2. `pipeline.py` sets environment variables for BAML in two places

- **Files:** `/pipeline.py` (lines 153-157), `/scripts/score_quality.py` (lines 607-612)
- **Description:** Both files set `OPENROUTER_MODEL`, `OPENROUTER_BASE_URL`, `OPENROUTER_SITE_URL`, `OPENROUTER_APP_NAME` from the scoring config. This is duplicated because score_quality.py can be run standalone or through the pipeline.
- **Impact:** Duplicate config-to-env bridging code. If BAML is removed (per H1), this goes away.
- **Remediation:** Remove the env var setting from `pipeline.py` (it's only needed for BAML, which score_quality.py already handles). Or centralize in `llm_providers.py`.

#### L3. Component YAML files are vestigial

- **Files:** `components/ingest.yaml`, `components/parse.yaml`, `components/clean_pii.yaml`
- **Description:** These define Kubeflow/KFP-style pipeline component specs referencing `distiller-pipeline:latest` Docker image. But the Docker image is incomplete (M7) and there's no pipeline definition file that composes them. No code references these files.
- **Impact:** Dead configuration. Suggests a container orchestration setup that doesn't work.
- **Remediation:** Remove or document as aspirational. If kept, fix the Dockerfile first.

#### L4. `format_size` shadows built-in `bytes`

- **File:** `/distiller/cli.py` (line 61)
- **Description:** `def format_size(bytes: int)` uses `bytes` as parameter name, shadowing the Python built-in.
- **Impact:** Minor. Can't use `bytes()` inside this function. No practical bug since the function doesn't need it.
- **Remediation:** Rename to `size` or `num_bytes`.

#### L5. Bare `except:` clauses in multiple places

- **Files:** `/distiller/cli.py` (lines 122, 142, 379, 527, 765), `/scripts/storage.py` (line 133)
- **Description:** Multiple bare `except:` clauses catch all exceptions silently, including `KeyboardInterrupt` and `SystemExit`.
- **Impact:** Can mask real errors during debugging.
- **Remediation:** Use `except Exception:` at minimum.

---

## Positive Observations

1. **Clean pipeline architecture.** The five-stage pipeline (ingest -> parse -> clean -> score -> export) has a clear data flow where each stage reads a file and writes a file. Easy to understand and debug.

2. **Idempotent ingestion.** The `ingest.py` checks for existing sessions before inserting, making re-runs safe. Incremental mode with timestamp tracking is well implemented.

3. **PII handling is solid.** The YAML-driven pattern approach with compiled regexes, separate redaction labels, and a log of counts (not values) is well designed for the use case.

4. **Heuristic scoring is thoughtful.** The six scoring dimensions with weighted combination produce meaningful quality signals without needing an LLM. The code is readable and the heuristics are reasonable.

5. **Tiered export is useful.** Creating high/good/diverse quality tiers is a practical feature for fine-tuning workflows where you want different data mixes.

6. **CLI is well-organized.** Click command structure with Rich output gives a polished user experience. The `status` and `paths` commands are helpful for debugging.

7. **Dependencies are reasonable** (aside from BAML). The core stack of click, rich, pyyaml, requests, openai is standard and appropriate.

---

## Prioritized Remediation Roadmap

### Phase 1: Remove dead code (high impact, low risk)
1. Delete `scripts/log_event.py` (C2)
2. Remove `feedback_signals` and `task_completions` from schema (C1)
3. Remove unused imports in ingest.py and score_quality.py (M5)
4. Add `sessions_path` to pipeline cleanup (M4)
5. Remove `get_ollama_models()` function (L1)

### Phase 2: Remove over-engineering (high impact, moderate risk)
6. Remove BAML entirely -- delete `baml_src/`, `baml_client/`, remove `baml-py` from pyproject.toml, remove BAML code path from score_quality.py (H1)
7. Remove `setup.sh` (H2)
8. Remove `include_thinking` parameter threading (M2)
9. Remove `next_turn` parameter (M3)
10. Simplify storage.py -- remove `LocalStorage`, remove unused ABC methods (H3)

### Phase 3: Consolidate and clean (medium impact, low risk)
11. Consolidate `get_db_path()` / `get_project_root()` into `distiller/paths.py` (M6)
12. Remove or fix component YAMLs and Dockerfile (L3, M7)
13. Remove unused `scoring` section from config or wire it up (M1)
14. Fix bare `except:` clauses (L5)
15. Fix `bytes` parameter shadowing (L4)

**Estimated lines of code removed:** ~800-1000 (out of ~2500 in source files)
**Estimated complexity reduction:** ~30-35%
