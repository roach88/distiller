# Security Review: Distiller

**Reviewer:** security-sentinel (automated)
**Date:** 2026-04-10
**Scope:** Full source code review of all pipeline scripts, CLI, config, schema, hooks, Dockerfile, and setup scripts
**Focus:** Code execution, trust bypass, path traversal, injection, OWASP-style vulnerabilities, secrets handling, PII exposure, data safety

---

## Executive Summary

Distiller is a local-first CLI tool with a moderate attack surface. The most serious risks center on (1) **executing remote shell scripts downloaded via curl with no integrity verification** during Ollama installation, (2) **path traversal vectors in the storage layer and file I/O**, and (3) **incomplete PII redaction patterns that will miss common sensitive data formats**, leading to potential data leakage in exported training sets. The codebase uses parameterized SQL queries throughout (good), but has several medium-severity issues around subprocess invocation, intermediate file handling, and overly broad exception suppression.

---

## Findings

### CRITICAL

#### C-1: Remote Code Execution via Unauthenticated Shell Script Download

**File:** `/Users/tyler/Dev/tools/distiller/distiller/cli.py`, lines 160-177
**Description:** The `install_ollama()` function downloads a shell script from `https://ollama.com/install.sh` via `curl` and immediately executes it with `sh`. There is no checksum verification, no GPG signature check, no pinning, and no user consent prompt before execution. A MITM attack, DNS hijack, or compromise of ollama.com would allow arbitrary code execution on the user's machine.
**Code:**
```python
result = subprocess.run(
    ["curl", "-fsSL", "https://ollama.com/install.sh", "-o", "/tmp/ollama_install.sh"],
    capture_output=True
)
if result.returncode == 0:
    result = subprocess.run(["sh", "/tmp/ollama_install.sh"], capture_output=True)
```
**Impact:** Full arbitrary code execution with the user's privileges.
**Remediation:**
- Remove automatic installation. Instead, print installation instructions and link the user to the official site.
- If auto-install is required: verify a SHA-256 checksum of the downloaded script, use HTTPS pinning, and require explicit user confirmation.
- At minimum, do not write to a predictable path (`/tmp/ollama_install.sh`) which is susceptible to symlink/TOCTOU attacks.

---

### HIGH

#### H-1: Incomplete PII Redaction Patterns -- Data Leakage Risk

**File:** `/Users/tyler/Dev/tools/distiller/config/pii_patterns.yaml`
**Description:** The PII patterns have significant gaps that will cause sensitive data to leak into exported training JSONL files:
- **Phone numbers:** Not matched at all.
- **SSNs / National IDs:** Not matched.
- **IP addresses:** Not matched.
- **Credit card numbers:** Not matched.
- **URLs with credentials:** Not matched (e.g., `https://user:pass@host`).
- **Slack/Discord webhook URLs:** Not matched (contain tokens).
- **Database connection strings:** Not matched (e.g., `postgresql://user:pass@host/db`).
- **`home_dir` replacement is too narrow:** Pattern `/Users/\\w+` only matches macOS paths. Linux paths (`/home/\\w+`) are not covered.
- **Bearer token pattern is JWT-only:** Does not match opaque bearer tokens.
- **The `secret` pattern** requires `secret` keyword prefix -- bare secrets (e.g., hex strings in config files) are not caught.

**Impact:** Training data exported from this pipeline may contain PII, credentials, or secrets that were not redacted. If this data is shared, uploaded to S3, or used for fine-tuning on third-party infrastructure, it constitutes a data breach.
**Remediation:**
- Add patterns for: phone numbers, SSNs, IP addresses (v4 and v6), credit card numbers, database connection strings, webhook URLs, URLs with embedded credentials.
- Expand `home_dir` replacement to cover `/home/\\w+` for Linux.
- Consider adding a catch-all high-entropy string detector for hex/base64 strings above a certain length.
- Add a "dry-run" mode that reports what _would_ be redacted without writing output, for manual review.

#### H-2: Path Traversal in LocalStorage Adapter

**File:** `/Users/tyler/Dev/tools/distiller/scripts/storage.py`, lines 64-67
**Description:** The `LocalStorage.save()` method joins user-provided `filename` with `base_path` without sanitizing for path traversal characters. A filename like `../../etc/cron.d/evil` would write outside the intended output directory.
```python
def save(self, filename: str, data: bytes) -> str:
    path = self.base_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
```
The same issue exists in `load()` and `exists()`.
**Impact:** Arbitrary file write/read if an attacker can influence the filename parameter (e.g., through a crafted S3 prefix, output prefix CLI argument, or machine ID).
**Remediation:**
- Resolve the path and verify it is within `base_path`:
  ```python
  resolved = (self.base_path / filename).resolve()
  if not str(resolved).startswith(str(self.base_path.resolve())):
      raise ValueError("Path traversal detected")
  ```

#### H-3: Intermediate Files Contain Unredacted Sensitive Data

**File:** `/Users/tyler/Dev/tools/distiller/pipeline.py`, lines 94-99, 228-231
**Description:** The pipeline writes intermediate files (`sessions.json`, `conversations.json`) to disk in the output directory. These files contain **unredacted** conversation data including potential secrets, PII, and full file contents from tool results. While `conversations.json` and `cleaned.json` are deleted at the end (line 228-231), `sessions.json` is **also** deleted -- but if the pipeline crashes between writing `sessions.json` and the cleanup step, the unredacted data persists on disk.

Additionally, the files are written with default permissions (likely 644), making them readable by other users on multi-user systems.
**Impact:** PII and secrets persist in plaintext on disk during pipeline execution. On crash, they persist indefinitely.
**Remediation:**
- Use `tempfile.NamedTemporaryFile` or `tempfile.mkdtemp` for intermediate files so they are in a restricted-permission temporary directory.
- Set restrictive file permissions (600) on intermediate files.
- Add a cleanup-on-crash handler (e.g., `try/finally` or `atexit`).
- Consider processing data in-memory pipeline stages instead of writing to disk.

#### H-4: S3 Bucket Name from Environment Without Validation

**File:** `/Users/tyler/Dev/tools/distiller/scripts/storage.py`, lines 154-156
**Description:** The S3 bucket name is taken from the `DISTILLER_S3_BUCKET` environment variable or CLI argument without validation. While boto3 itself will reject invalid bucket names, there is no validation that the bucket belongs to the expected account or region. Combined with the lack of encryption settings, data uploaded to S3 may be stored unencrypted.
**Impact:** Training data containing potentially sensitive information uploaded to the wrong bucket or without encryption.
**Remediation:**
- Validate bucket name format.
- Use `ServerSideEncryption='aws:kms'` or `'AES256'` in `put_object` calls.
- Consider adding a bucket ownership check.

---

### MEDIUM

#### M-1: Subprocess Calls Without Full Path Qualification

**File:** `/Users/tyler/Dev/tools/distiller/distiller/cli.py`, lines 110, 127-128, 152-153, 184
**Description:** Multiple subprocess calls use unqualified command names (`which`, `ollama`, `brew`, `curl`, `sh`, `launchctl`, `crontab`). On a compromised PATH, a malicious binary could be executed instead.
**Impact:** Code execution if PATH is manipulated.
**Remediation:** Use full paths for system binaries (e.g., `/usr/bin/which`, `/usr/bin/curl`) or validate PATH before use.

#### M-2: Broad Exception Suppression Hides Security-Relevant Errors

**Files:** Multiple locations
- `cli.py` lines 121, 141, 378, 527, 765 (bare `except:`)
- `log_event.py` line 257 (`except Exception`)
- `storage.py` line 132 (bare `except:`)

**Description:** Bare `except:` clauses suppress all errors including `KeyboardInterrupt`, `SystemExit`, and security-relevant exceptions like `PermissionError` or `ssl.SSLError`. This makes it impossible to detect and respond to security events.
**Impact:** Security errors (certificate failures, permission denials) are silently swallowed.
**Remediation:** Replace bare `except:` with specific exception types. At minimum, use `except Exception:` and log the error.

#### M-3: SQL Schema Uses `executescript()` Without Input Validation

**File:** `/Users/tyler/Dev/tools/distiller/scripts/init_db.py`, line 56
**Description:** `conn.executescript(schema_sql)` reads the SQL file from disk and executes it as a script. While the schema file is part of the repository, if the `schema/raw_logs.sql` file is tampered with (e.g., supply-chain attack, symlink to malicious file), arbitrary SQL would execute.
**Impact:** Database manipulation if schema file is compromised.
**Remediation:** Validate the schema file content (e.g., checksum) or use individual `CREATE TABLE` statements in code instead of reading from a file.

#### M-4: OpenRouter API Key Exposed in Process Environment

**File:** `/Users/tyler/Dev/tools/distiller/scripts/score_quality.py`, lines 607-612
**Description:** The scoring config values are copied into `os.environ`, making them visible to any child process and in `/proc/[pid]/environ` on Linux.
```python
os.environ['OPENROUTER_MODEL'] = config.get('model', ...)
os.environ['OPENROUTER_BASE_URL'] = openrouter_config.get('base_url', ...)
```
The same pattern appears in `pipeline.py` lines 153-157.
**Impact:** API keys and configuration leaked to child processes and potentially visible in process listings.
**Remediation:** Pass configuration directly to provider constructors rather than through environment variables.

#### M-5: `sys.path` Manipulation for Imports

**File:** `/Users/tyler/Dev/tools/distiller/scripts/score_quality.py`, line 34
**Description:** `sys.path.insert(0, str(Path(__file__).parent.parent))` modifies the import path at runtime. If an attacker can place a malicious `distiller/` directory earlier in the path, they could hijack imports.
**Impact:** Import hijacking in certain deployment scenarios.
**Remediation:** Use proper package installation (`pip install -e .`) instead of path manipulation.

#### M-6: Database Path Override via Environment Variable

**Files:** `scripts/ingest.py` line 53, `scripts/log_event.py` line 29, `distiller/cli.py` line 39
**Description:** `DISTILLER_DB_PATH` environment variable controls the database path without path validation. An attacker who can set environment variables could redirect reads/writes to arbitrary locations.
**Impact:** Data exfiltration or corruption if environment is compromised.
**Remediation:** Validate that the resolved path is within expected directories.

#### M-7: Ollama Base URL from Config File Without TLS Enforcement

**File:** `/Users/tyler/Dev/tools/distiller/distiller/llm_providers.py`, line 102
**Description:** The Ollama base URL defaults to `http://localhost:11434` (plaintext HTTP). The OpenRouter base URL is configurable in `scoring.yaml`. If the Ollama URL is changed to a remote host without TLS, conversation data (which may still contain residual PII after imperfect redaction) is sent in cleartext.
**Impact:** Data interception on the network.
**Remediation:** Warn or block non-localhost HTTP URLs. Require HTTPS for any non-localhost endpoint.

#### M-8: Conversation Content Sent to External LLM for Scoring

**Files:** `scripts/score_quality.py` lines 318-350, `distiller/llm_providers.py` lines 68-93
**Description:** Cleaned (but potentially incompletely redacted, per H-1) conversation content is sent to external LLM APIs (OpenRouter) for quality scoring. The `format_conversation_for_judge()` function truncates but does not re-redact content before sending.
**Impact:** Residual PII/secrets that survived redaction are sent to third-party API providers.
**Remediation:**
- Run redaction again on the formatted prompt before sending to LLM.
- Document clearly that LLM scoring sends data to external APIs.
- Consider a "local-only" mode that refuses to send data externally.

---

### LOW

#### L-1: Predictable Temporary File Path

**File:** `distiller/cli.py`, lines 162-166
**Description:** `/tmp/ollama_install.sh` is a predictable path. A local attacker could create a symlink at this path pointing to a sensitive file, and the `curl` command would overwrite it.
**Impact:** File overwrite via symlink attack (requires local attacker).
**Remediation:** Use `tempfile.mkstemp()` for temporary files.

#### L-2: Machine ID Leaks Username and Hostname

**File:** `scripts/storage.py`, lines 27-30
**Description:** `get_machine_id()` exposes `$USER` and `hostname` in output filenames and S3 keys.
**Impact:** Information disclosure (username, hostname) in exported data.
**Remediation:** Use a hash or UUID instead of raw username/hostname.

#### L-3: No Rate Limiting on LLM API Calls

**File:** `scripts/score_quality.py`, lines 484-496
**Description:** The scoring loop calls the LLM API for every conversation without rate limiting or backoff. This could result in API key exhaustion or unexpected charges.
**Impact:** Financial impact from uncontrolled API usage.
**Remediation:** Add configurable rate limiting and budget caps.

#### L-4: Dockerfile Installs Minimal Dependencies

**File:** `Dockerfile`, line 10
**Description:** The Dockerfile only installs `pyyaml` but the pipeline requires `requests`, `boto3`, `openai`, `python-dotenv`, and `click`. This Dockerfile appears incomplete/non-functional.
**Impact:** Misleading Dockerfile that does not actually produce a working image.
**Remediation:** Update to install all required dependencies, preferably from `pyproject.toml`.

#### L-5: `setup.sh` Modifies Shell RC Files Without Backup Verification

**File:** `setup.sh`, lines 65-69
**Description:** The sed command creates a `.bak` file but the script does not verify the backup was created successfully before modifying the RC file. The `grep`/`sed` pattern matching is also fragile.
**Impact:** Potential shell configuration corruption.
**Remediation:** Use a more robust pattern for identifying and replacing the distiller block.

#### L-6: No Input Size Limits on Session File Parsing

**File:** `scripts/ingest.py`, line 143
**Description:** Session JSONL files are read line-by-line (good), but there is no limit on the number of lines or total file size. A maliciously large file could cause memory exhaustion.
**Impact:** Denial of service via resource exhaustion.
**Remediation:** Add configurable maximum file size and line count limits.

#### L-7: `started_at` Column Declared NOT NULL but Nullable in Ingest

**File:** `schema/raw_logs.sql` line 13 vs `scripts/ingest.py` line 252
**Description:** The schema declares `started_at TIMESTAMP NOT NULL`, but the ingest code passes `session_data.get("started_at")` which may be `None` if no timestamp is found in the session file. This would cause a database constraint violation and data loss.
**Impact:** Data integrity issue -- sessions without timestamps fail to insert silently.
**Remediation:** Generate a fallback timestamp (e.g., file modification time) when `started_at` is None.

---

## Positive Observations

1. **Parameterized SQL queries throughout.** All database operations use `?` placeholders, preventing SQL injection. This is done correctly and consistently across `ingest.py`, `log_event.py`, and `init_db.py`.

2. **Idempotent session ingestion.** The `session_exists()` check before insertion prevents duplicate data and makes re-runs safe.

3. **Foreign keys enabled.** The schema uses `PRAGMA foreign_keys = ON` and defines proper `REFERENCES` with `ON DELETE CASCADE`, maintaining referential integrity.

4. **`.env` file properly gitignored.** The `.gitignore` excludes `.env`, `.env.local`, `*.pem`, and `*.key`, reducing the risk of accidental secret commits.

5. **API key loaded from environment, not hardcoded.** The OpenRouter API key is read from `OPENROUTER_API_KEY` env var (loaded via `dotenv`), not embedded in source code.

6. **Redaction log contains counts only, not actual values.** The `clean_pii.py` redaction log writes match counts per pattern, never logging the actual matched sensitive data.

7. **Intermediate files cleaned up.** The pipeline deletes `conversations.json`, `cleaned.json`, `scored.json`, and `redaction_log.json` after completion.

8. **Hook script exits 0 to avoid breaking Claude Code.** The `log_interaction.sh` hook script always exits 0 even on failure, preventing the logging infrastructure from disrupting the user's workflow.

9. **Timeout on hook execution.** The shell hook uses `timeout 5` to prevent hanging, which is a good defensive practice.

10. **Schema uses CHECK constraints.** The `role` and `signal_type` columns use CHECK constraints to enforce valid values at the database level.

---

## Prioritized Remediation Roadmap

### Immediate (This Week)

1. **C-1:** Remove auto-download-and-execute of Ollama install script. Replace with printed instructions.
2. **H-1:** Expand PII patterns to cover phone numbers, IP addresses, SSNs, credit cards, connection strings, Linux home paths.
3. **H-3:** Wrap pipeline in try/finally to guarantee intermediate file cleanup on crash. Set file permissions to 600.

### Short-Term (This Sprint)

4. **H-2:** Add path traversal validation to `LocalStorage` methods.
5. **M-4:** Remove `os.environ` manipulation for config passing; pass config objects directly.
6. **M-8:** Add explicit documentation/warning about data sent to external LLM APIs. Consider re-redacting before sending.
7. **H-4:** Add `ServerSideEncryption` parameter to S3 `put_object` calls.

### Medium-Term (Next Sprint)

8. **M-1:** Use full paths for subprocess calls to system binaries.
9. **M-2:** Replace bare `except:` clauses with specific exception types.
10. **M-7:** Enforce HTTPS for non-localhost LLM endpoints.
11. **L-3:** Add rate limiting and budget caps for LLM API calls.
12. **M-6:** Validate `DISTILLER_DB_PATH` resolves to an expected location.

### Long-Term (Backlog)

13. **L-2:** Hash or anonymize machine ID in output filenames.
14. **L-4:** Fix Dockerfile to install all required dependencies.
15. **L-6:** Add input size limits for session file parsing.
16. **M-5:** Use proper package installation instead of `sys.path` manipulation.
17. **M-3:** Consider embedding schema in Python code instead of reading from file.

---

*Report generated by security-sentinel. All file paths are absolute and reference the repository at `/Users/tyler/Dev/tools/distiller/`.*
