# Security Review Findings — 2026-04-10

## Result: No Exploitable Vulnerabilities

No HIGH or MEDIUM confidence security vulnerabilities were identified. The items below are **code quality improvements** (defense-in-depth) — not exploitable in practice because all input sources are trusted CLI arguments.

---

### 1. Unescaped CLI args in cron command

**File:** `scripts/setup_schedule.py:64,130`
**Category:** Defense-in-depth — command injection surface
**Risk:** None in practice (CLI args are trusted)

`--s3-bucket` and `--s3-prefix` values are interpolated directly into a shell command string written to crontab without `shlex.quote()`.

```python
extra_args = f"--s3-bucket {s3_bucket} --s3-prefix {s3_prefix}"
```

**Recommendation:** Wrap with `shlex.quote()` to guard against accidental breakage from bucket names containing spaces or shell metacharacters.

---

### 2. Unescaped CLI args in launchd plist XML

**File:** `scripts/setup_schedule.py:88-91`
**Category:** Defense-in-depth — XML injection surface
**Risk:** None in practice (CLI args are trusted)

`s3_bucket` and `s3_prefix` are embedded directly into XML `<string>` elements via f-strings without escaping `<`, `>`, or `&`.

```python
extra_args_lines.append(f"        <string>{s3_bucket}</string>")
```

**Recommendation:** Use `xml.sax.saxutils.escape()` before embedding values into XML.

---

### 3. `asyncio.run()` called repeatedly in a loop

**File:** `scripts/score_quality.py:393`
**Category:** Reliability — not a security issue
**Risk:** Crashes with `RuntimeError` if called from within an existing event loop (e.g. Jupyter, async frameworks)

```python
score = asyncio.run(baml_client.JudgeConversation(...))
```

**Recommendation:** Create a single event loop outside the loop and use `loop.run_until_complete()`, or restructure as a proper async function.

---

## Verified Secure Patterns

- SQL queries use parameterized `?` placeholders
- YAML parsing uses `yaml.safe_load()`
- API keys loaded from environment variables, not hardcoded
- No `eval()`, `exec()`, or `pickle.load()` usage
- No web-facing endpoints — CLI pipeline with no network attack surface
