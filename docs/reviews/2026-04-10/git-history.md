# Git History Analysis Report -- Distiller

**Date:** 2026-04-10
**Repo:** /Users/tyler/Dev/tools/distiller/
**Analyzed by:** git-history-analyzer agent
**Commits analyzed:** 11 (a092bb2 through b97ec9b)
**Date range:** 2025-12-17 to 2025-12-29

---

## Executive Summary

Distiller is an early-stage project (11 commits, single author, no releases) that was created as a monolithic initial commit of 6,539 lines, then received a single large feature commit (2,097 additions) followed by 9 README-only polish commits in a 2-hour burst. The project has strong commit message discipline and a clear refactoring direction, but suffers from a "big bang" development style that concentrates risk in oversized commits, has stale tests that haven't been updated since the initial commit, and carries untracked test artifacts that suggest incomplete work.

---

## Findings

### CRITICAL

#### C1: Tests have not been updated since the initial commit

**Description:** All test files (1,373 lines across 4 files) were committed only in the initial release (a092bb2). Commit f8a42bb introduced major changes to `cli.py` (removed 157 lines, added 25), `score_quality.py` (+95/-48), `export_chatml.py` (+146/-5), added `llm_providers.py` (178 lines), and added the entire BAML integration -- yet zero test files were touched.

**Evidence:**
```
git log --format="%h %s" -- tests/
a092bb2 Initial release: Distiller CLI for Claude Code training data extraction
```
The only commit touching `tests/` is the initial one. Meanwhile, the BAML commit restructured the scoring pipeline, extracted LLM provider logic, and changed CLI commands (removed `setup-model`).

**Impact:** The test suite is almost certainly out of sync with the codebase. Tests for removed functionality (Flow-Judge setup) likely still exist or pass vacuously. New functionality (BAML scoring, OpenRouter provider, restructured export) has no test coverage.

**Remediation:** Audit existing tests against current code. Write tests for `llm_providers.py`, BAML scoring path, updated `export_chatml.py` filtering, and the revised CLI commands.

---

### HIGH

#### H1: Oversized initial commit (6,539 lines, 29 files)

**Description:** The initial commit (`a092bb2`) introduced the entire project as a single commit: CLI, pipeline, all scripts, tests, schema, config, Dockerfile, and documentation. This is 75% of the total codebase by line count.

**Evidence:**
```
29 files changed, 6539 insertions(+)
```
Individual files in this commit range from 957 lines (cli.py) to 20 lines (components/parse.yaml). The commit includes production code, tests, infrastructure (Dockerfile, setup.sh), schema, and documentation all in one.

**Impact:** No way to review, bisect, or understand the evolution of design decisions. If a regression is found in initial logic, `git bisect` is useless -- everything is commit zero. Code review of a 6,500-line commit is effectively impossible.

**Remediation:** For future development, adopt incremental commits: scaffold first, then core logic, then tests, then infrastructure. Not actionable retroactively, but establishes the pattern going forward.

#### H2: Large feature commit with mixed concerns (f8a42bb)

**Description:** Commit f8a42bb ("Add BAML-based LLM scoring and improve export capabilities") changes 25 files with 2,097 additions and 329 deletions. It simultaneously: adds BAML integration (15 new files), extracts LLM provider logic, modifies scoring, enhances export, refactors CLI, and updates README.

**Evidence:**
```
25 files changed, 2097 insertions(+), 329 deletions(-)
```
The commit message itself lists 7 bullet points of unrelated changes. This is at least 4 separate logical changes bundled into one commit.

**Impact:** Impossible to revert BAML integration without also reverting CLI simplification and export enhancements. Difficult to understand which change caused any particular regression. Code review burden is excessive.

**Remediation:** Future feature work should be broken into atomic commits: (1) extract LLM providers, (2) add BAML types/client, (3) wire BAML into scoring, (4) enhance export, (5) update docs. Each independently revertible.

#### H3: Generated code committed to repository (baml_client/)

**Description:** The `baml_client/` directory contains 1,210 lines of auto-generated Python code (14 files) committed directly to the repo. This is a generated client from BAML source definitions in `baml_src/` (3 files, 53 lines).

**Evidence:**
```
baml_client/ -- 1,210 lines across 14 files
baml_src/   -- 53 lines across 3 files
```
The client includes runtime, parser, config, type builders, watchers, and tracing -- all generated from 53 lines of BAML definitions.

**Impact:** Inflates repository size. Generated code diffs create noise in code review. Risk of generated code drifting from source definitions if regeneration is forgotten. No `.gitignore` rule for `baml_client/`.

**Remediation:** Add `baml_client/` to `.gitignore` and add a build step to regenerate it. Alternatively, document the generation command and add a CI check that verifies the generated code matches source.

---

### MEDIUM

#### M1: Untracked test artifacts in working directory

**Description:** Five JSON files and a TESTING_TODO.md are sitting untracked in the repo root, containing test data from manual testing sessions on 2025-12-28.

**Evidence:**
```
?? TESTING_TODO.md
?? test_conversations.json
?? test_scored.json
?? test_scored_baml.json
?? test_scored_heuristic.json
?? test_scored_unified.json
```
These were created during manual testing of the BAML integration (per TESTING_TODO.md) but never cleaned up or committed.

**Impact:** Clutters the working tree. Risk of accidental commit containing test data. The TESTING_TODO.md contains 239 lines of manual test steps that should be either automated or discarded.

**Remediation:** Either (a) add `test_*.json` and `TESTING_TODO.md` to `.gitignore`, or (b) convert the manual test procedures into automated tests and delete the artifacts.

#### M2: README churn dominates commit history (9 of 11 commits)

**Description:** README.md has been modified in 10 of 11 commits. After the BAML feature commit, 8 consecutive commits (3826e37 through b97ec9b) modify only README.md, all within a 2-hour window on 2025-12-29.

**Evidence:**
```
Commits touching README: 10 of 11
README-only commits (post-feature): 8
Time span of README commits: 08:57 to 10:10 (73 minutes)
```
Changes include: generalize examples, restructure, clean formatting, add .env.example, fix markdown linting, add PATH setup, switch to uv, simplify PATH.

**Impact:** README polish is valuable but the rapid micro-commits suggest iterative refinement that could have been a single "Polish README" commit. The history reads like a live editing session rather than deliberate development milestones.

**Remediation:** For documentation-only changes, batch related edits into fewer commits. Use `git commit --fixup` and interactive rebase to squash refinement commits before pushing.

#### M3: No version tags or releases

**Description:** Despite being at version 0.1.0 (per pyproject.toml), no git tags exist. The project has no releases or release process.

**Evidence:**
```
git tag -l
(empty)
```

**Impact:** No way to reference a specific release. Users installing from git have no stable reference points. Makes dependency pinning impossible for downstream users.

**Remediation:** Tag the current HEAD as `v0.1.0`. Establish a release process (even manual tagging) for future milestones.

#### M4: No branch strategy -- all work on main

**Description:** All 11 commits are on the `main` branch. No feature branches, no pull requests, no merge commits.

**Evidence:**
```
git branch -a
* main
  remotes/origin/HEAD -> origin/main
  remotes/origin/main
```

**Impact:** For a solo project this is acceptable but limits the ability to experiment safely, get code review, or maintain a clean main branch. The large BAML commit (H2) would have benefited from a feature branch and review.

**Remediation:** Use feature branches for non-trivial changes. Even solo, the PR workflow creates a review checkpoint and clean history.

#### M5: Dockerfile and INSTALL.md potentially stale

**Description:** Both `Dockerfile` and `INSTALL.md` were created in the initial commit and never updated, despite significant changes to dependencies (BAML, python-dotenv), CLI commands (removal of setup-model), and installation method (switch from pip to uv).

**Evidence:**
```
git log --format="%h %s" -- Dockerfile INSTALL.md
a092bb2 Initial release
```
README was updated to reference `uv` instead of `pip`, but INSTALL.md still reflects the initial setup.

**Impact:** Users following INSTALL.md will get outdated instructions. Dockerfile may fail to build with current dependencies.

**Remediation:** Audit Dockerfile and INSTALL.md against current project state. Either update them or remove them if README is the canonical source.

---

### LOW

#### L1: .gitignore blocks `docs/` directory

**Description:** The `.gitignore` contains `docs/` which will ignore any documentation added to the repository, including this review.

**Evidence:**
```
# BMAD framework (development artifacts)
.bmad/
docs/
```

**Impact:** Any `docs/` content must be force-added with `git add -f`. This was likely inherited from a template or previous framework usage.

**Remediation:** Remove `docs/` from `.gitignore` or be more specific (e.g., `docs/bmad/` if only BMAD docs should be excluded).

#### L2: 100% AI co-authored commits

**Description:** All 11 commits have the `Co-Authored-By: Claude Opus 4.5` trailer and "Generated with Claude Code" annotation.

**Evidence:**
```
11 of 11 commits contain "Co-Authored-By" in body
11 of 11 commits contain "Claude Code" in body
```

**Impact:** This is informational, not a problem. It does suggest that the project was largely AI-assisted from inception, which is consistent with the large commit sizes (AI tends to generate complete solutions rather than incremental changes).

**Remediation:** None required. Consider whether the AI-generation pattern contributes to the oversized commit problem (H1, H2) and adjust prompting accordingly.

#### L3: Commit message style is consistent but informal

**Description:** Commit messages use imperative mood consistently ("Add", "Fix", "Clean", "Simplify") with an average length of 42 characters and 6 words. Messages are descriptive but the body text (when present) is adequate.

**Evidence:**
```
Verb prefixes: Add(4), Switch(1), Simplify(1), Restructure(1), Initial(1), Generalize(1), Fix(1), Clean(1)
Length range: 26-71 characters
```

**Impact:** Minor. Consistent convention is good. Slightly more descriptive subjects would improve scannability.

**Remediation:** No action needed. The convention is clean.

---

## Positive Observations

1. **Commit message discipline:** Imperative mood, concise subjects, descriptive bodies for complex changes. The BAML commit includes a 7-point bullet list explaining every change.

2. **Clear refactoring trajectory:** The BAML commit shows intentional architecture improvement -- extracting LLM providers from the monolithic CLI, adding structured output via BAML, making scoring configurable. The direction is sound even if the commit granularity is coarse.

3. **CLI decomposition is well-motivated:** Moving from a 957-line cli.py to 825 lines by extracting `llm_providers.py` (178 lines) shows awareness of single-responsibility concerns. The extracted module is cohesive.

4. **Configuration externalization:** Adding `config/scoring.yaml`, `.env.example`, and separating API keys from code shows good operational hygiene.

5. **Comprehensive .gitignore:** Covers Python artifacts, IDEs, secrets, data directories, and logs. The `.env` exclusion is correct and important.

6. **Initial test investment:** 1,373 lines of tests in the initial commit (3 test files + conftest) shows testing was considered from the start, even though maintenance has lapsed.

7. **Documentation awareness:** The README has received significant attention. The restructuring for clarity (commit 55aec17) shows user-empathy -- leading with problem/value rather than implementation details.

---

## Prioritized Remediation Roadmap

### Phase 1: Immediate (address before next feature work)

1. **Update tests to match current codebase** (C1) -- Audit test_ingest.py, test_log_event.py, test_schema.py against current code. Remove tests for deleted functionality. Add tests for llm_providers.py and BAML scoring path.

2. **Clean up untracked artifacts** (M1) -- Delete or gitignore the test JSON files and TESTING_TODO.md. Convert any valuable manual test steps to automated tests first.

3. **Audit Dockerfile and INSTALL.md** (M5) -- Update or remove stale deployment documentation.

### Phase 2: Process improvements (adopt for ongoing work)

4. **Adopt atomic commits** (H1, H2) -- Break feature work into focused, independently revertible commits. One logical change per commit.

5. **Use feature branches** (M4) -- Even for solo work, create branches for non-trivial changes. Provides review checkpoint and clean history.

6. **Handle generated code** (H3) -- Either gitignore `baml_client/` with a build step, or add a CI check for regeneration consistency.

### Phase 3: Release hygiene

7. **Tag v0.1.0** (M3) -- Tag current HEAD. Establish tagging convention for future releases.

8. **Fix .gitignore docs/ exclusion** (L1) -- Remove or narrow the `docs/` exclusion to allow documentation in the repository.

---

## Appendix: Key Statistics

| Metric | Value |
|--------|-------|
| Total commits | 11 |
| Total lines added | 8,884 |
| Total lines deleted | 587 |
| Net lines | 8,297 |
| Authors | 1 (roach88) |
| AI co-authored | 11/11 (100%) |
| Branches | 1 (main) |
| Tags/releases | 0 |
| Date range | 2025-12-17 to 2025-12-29 (12 days) |
| Active development days | 2 |
| Files with most churn | README.md (10 commits), cli.py (2), score_quality.py (2), export_chatml.py (2), pipeline.py (2) |
| Largest commit | a092bb2 -- 6,539 additions, 29 files |
| Second largest | f8a42bb -- 2,097 additions, 329 deletions, 25 files |
| Test files last updated | 2025-12-17 (initial commit) |
| Untracked files | 7 (5 JSON + TESTING_TODO.md + review-findings.md) |
