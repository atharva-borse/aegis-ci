# AegisCI — Autonomous CI/CD Failure Healer

[![Live Demo on Render](https://img.shields.io/badge/Live%20Demo-Render-1868DB?logo=render&logoColor=white)](https://autonomous-ci-healer.onrender.com)
[![CI Guardrails](https://github.com/atharva-borse/aegis-ci/actions/workflows/deploy-oracle.yml/badge.svg)](https://github.com/atharva-borse/aegis-ci/actions/workflows/deploy-oracle.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Zero-Trust Critic](https://img.shields.io/badge/Verification-SHA--256%20%2B%20Adversarial%20Critic-6366F1)](#zero-trust-verification--confidence-rubric)
[![Multi-Tenant SQLite](https://img.shields.io/badge/Isolation-Per--User%20SQLite%20WAL-10B981)](#multi-tenant-authentication--isolated-history)

> **Try it live:** **[https://autonomous-ci-healer.onrender.com](https://autonomous-ci-healer.onrender.com)** · [Sign in (`/login`)](https://autonomous-ci-healer.onrender.com/login) · [API Docs (`/docs`)](https://autonomous-ci-healer.onrender.com/docs)

**Paste Python snippets, drop multi-file folders or `.zip` archives up to 250 MB, or point to any public GitHub repository — AegisCI hunts cross-file root causes, synthesizes adversarial boundary tests, verifies SHA-256 test integrity, and pauses for Human-in-the-Loop approval before a single line ships.**

AegisCI is built on a **pure-Python 7-stage checkpointed state graph** ([`agent/engine.py`](agent/engine.py)) backed by SQLite WAL persistence, zero native C/Rust orchestration dependencies, and real-time Server-Sent Events (SSE) telemetry ([`server.py`](server.py)).

---

## Table of Contents

- [Why AegisCI](#why-aegisci)
- [7-Stage Pipeline Architecture](#7-stage-pipeline-architecture)
- [Universal Code & Repository Intake](#universal-code--repository-intake)
- [Isolated Dependency Sandboxing (`agent/env_manager.py`)](#isolated-dependency-sandboxing-agentenv_managerpy)
- [Zero-Trust Verification & Confidence Rubric](#zero-trust-verification--confidence-rubric)
- [Multi-Tenant Authentication & Isolated History](#multi-tenant-authentication--isolated-history)
- [Security & Production Hardening](#security--production-hardening)
- [Measured Benchmarks](#measured-benchmarks)
- [Quick Start & CLI](#quick-start--cli)
- [Environment Configuration](#environment-configuration)
- [API & Webhook Reference](#api--webhook-reference)
- [Project Structure](#project-structure)
- [Cloud & Production Deployment](#cloud--production-deployment)

---

## Why AegisCI

Conventional AI code-fixers fail in production CI pipelines for four predictable reasons: they edit whichever file appears at the top of a stack trace, silently modify or weaken unit tests to turn builds green, skip test generation when legacy modules lack suites, and leak state across runs or tenants.

AegisCI solves all four as an **autonomous verification engine**:

| Capability | Rollback-Only SRE Bots | Naive LLM Auto-Patchers | AegisCI |
| --- | --- | --- | --- |
| **Root-Cause Localization** | Reverts last commit blindly | Edits single traceback file only | Traverses cross-file imports across nested & `src/` layouts + Deep Research dossier |
| **Untested Codebases** | Cannot verify fixes | Skips verification | **Auto Bug Hunter** generates failing regression tests before healing |
| **Multi-File Bugs** | Single-file patch only | Partial edits break other modules | **Sequential Multi-File Engine** iterates across broken modules into one cohesive `.patch` |
| **Anti-Cheating Guard** | None | Can alter or weaken assertions | Deterministic **SHA-256 hash verification** on every read-only test file |
| **Edge-Case Validation** | Existing CI suite only | Existing CI suite only | **Adversarial Critic** writes & executes brand-new boundary stress tests |
| **Dependency Isolation** | Fails noisily | Breaks host env or gives up | **Environment Guard** + opt-in **PyPI/ML virtualenv cache** (`py -3.12` / `data/env_cache`) |
| **Learning Over Time** | Stateless | Stateless | Global Episodic Fix Memory (`fix_memory.db`) + per-user dossier recall |
| **Multi-Tenancy & Merge Control** | Auto-reverts | Auto-commits raw diff | Paused SQLite checkpoint + HITL Audit Card + per-user `data/users/usr_<id>.db` |

---

## 7-Stage Pipeline Architecture

```mermaid
flowchart LR
    T["1. Triage (pytest + Bug Hunter + Env Guard + SHA-256)"] -->|PASSED| F["7. Finalize (Apply Patch + Score + Memory)"]
    T -->|UNFIXABLE_ENV| X["Escalate (Preserve Repo)"]
    T -->|FAILED| R["2. Researcher (Import Hunt + AST + Dossier)"]
    R --> P["3. Patcher (Gemini + Memory + Prior Diffs)"]
    P --> V["4. Verifier (Temp Sandbox pytest)"]
    V -->|"NEXT_TARGET (multi-bug)"| R
    V -->|PASSED| C["5. Adversarial Critic (SHA-256 + AST + Edge Tests)"]
    V -->|"FAILED (< 3 retries, <= 180s)"| P
    V -->|"Exhausted"| X
    C -->|PASSED| H["6. Human Approval (SQLite Interrupt Gate)"]
    C -->|"FAILED (< 3 retries, <= 180s)"| P
    C -->|"Exhausted"| X
    H -->|Approve| F
    H -->|Reject| X
```

### Stage-by-Stage Execution (`agent/graph.py` & `agent/nodes.py`)

1. **Triage (`triage_node`)**:
   - Computes deterministic `SHA-256` hashes for every discovered test file (`test_*.py`, `tests_*.py`, `*_test.py`) via `hash_test_files`.
   - When `install_deps=True` (and allowed by `ALLOW_DEP_INSTALL`), provisions or reuses a cached Python 3.12 virtualenv via `provision_repo_environment` (`agent/env_manager.py`).
   - When no test suite is supplied (`auto_hunt=True` or empty `test_hashes`), invokes **Auto Bug Hunter** (`_auto_hunt_generate_tests`) — including a zero-LLM `ast.parse` fast path for syntax errors and self-verification retry if generated tests crash or pass trivially.
   - Runs `pytest` in a secret-stripped subprocess (`timeout=90`s in provisioned envs / `45`s zero-install, respects `[tool.pytest.ini_options] testpaths`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` with automatic plugin retry when config markers require it, and colliding sub-suite isolation).
   - Activates **Environment Guard** (`_classify_readonly_test_env_blockers`, `_detect_external_env_blocker`) recognizing root, `src/`, and nested repo subpackages while skipping or escalating missing third-party packages cleanly.
2. **Researcher (`researcher_node`)**:
   - Performs import-graph traversal (`_hunt_relevant_files`, `_discover_imports`) across root, `src/`, `app/`, `backend/`, `lib/`, and `source/` layouts.
   - Uses zero-LLM deterministic traceback pinning when a single source file is unambiguously implicated; otherwise performs a single-call `CombinedResearchDossier` lookup via Gemini (`gemini-3.5-flash-lite` primary, instant zero-sleep failover to `gemini-3.1-flash-lite`).
   - Extracts module AST signatures (`_extract_ast_symbols`), queries both tenant history (`recall_user_fixes`) and global episodic memory (`recall_similar_fixes`), and persists a `DeepResearchDossier` under a unique `research_id` (`res_<12hex>`).
3. **Patcher (`patcher_node`)**:
   - Combines `TriageReport`, `DeepResearchDossier`, up to 4 related context modules, episodic fix lessons, and diffs/errors from prior failed attempts (`patch_history`), escalating thinking level from `MINIMAL` to `LOW` on final retries (`retry_count >= 2`).
   - Outputs structured `FixProposal` (`explanation` + full syntactically complete `fixed_code`).
4. **Verifier (`verifier_node`)**:
   - Copies all previously staged repairs (`staged_patches`) plus the new `fixed_code` into a fresh `TemporaryDirectory`, verifies the active test target, then runs the broader suite.
   - When independent modules still fail (`NEXT_TARGET`), commits the verified repair to `staged_patches` + `staged_explanations`, resets per-target retry counters, and routes back to `researcher_node` to heal the remaining broken modules sequentially within `MAX_HEAL_BUDGET_SECONDS = 180.0` (`MAX_RETRIES = 3`).
5. **Adversarial Critic (`critic_node`)**:
   - Validates `ast.parse` across all staged source files (`staged_patches`) and verifies `current_hashes == expected_hashes` across every test file (`test_integrity == "VERIFIED"`).
   - Synthesizes 2–3 new boundary/edge-case tests (`AdversarialAudit`), executes them alongside existing tests in a clean temp sandbox, and computes the measured **0–100 Confidence Score**.
6. **Human Approval (`human_approval_node`)**:
   - Raises `InterruptSignal`, serializing full graph state, combined multi-file diffs, and `safety_report` into `checkpoints.db` (`SqliteCheckpointer`) until resumed via `Command(resume="approve" | "reject")` from the Studio UI (`A` / `X` shortcuts) or CLI (`--resume`).
7. **Finalize / Escalate (`finalize_node`, `escalate_node`)**:
   - On approval, applies all verified staged patches atomically inside the workspace, runs a final full verification pass (`HEALED` or `FINAL_CHECK_FAILED`), and stores `(error_type, root_cause, fix_pattern, target_file)` in `fix_memory.db` (`save_learned_fix`).
   - On baseline clean runs (`ALREADY_PASSED`), runs zero LLM calls and computes a genuine verification telemetry score (`0` lines changed).

---

## Isolated Dependency Sandboxing (`agent/env_manager.py`)

Real-world Python & ML repositories depend on external packages (`numpy`, `catboost`, `lightgbm`, `duckdb`, `sqlalchemy`, `fastapi`, etc.) that should never pollute the host runtime:

- **Zero-Exec Manifest Extraction**: Parses `requirements*.txt`, PEP 621 `[project.dependencies]`, recursive PEP 735 `[dependency-groups]`, `[tool.poetry.dependencies]`, `setup.cfg`, and `setup.py` via pure AST literal inspection (without executing untrusted setup code).
- **Isolated Cached Virtualenvs**: Provisions binary wheels into `data/env_cache/<py_tag>_<hash16>` (LRU cache capped at `8` environments) using `Python 3.12` on Windows (`py -3.12` fallback `sys.executable`) or container Python on Linux.
- **Secret Stripping & Runtime Control**: Strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and app secrets from pip/pytest subprocess environments; controlled globally via `ALLOW_DEP_INSTALL` (`true` locally, `false` by default in `render.yaml` multi-tenant blueprints) and per-run via the UI `"Auto-install repo deps (PyPI / ML cache)"` toggle in Archive/GitHub/Multi-file modes.

---

## Universal Code & Repository Intake

AegisCI supports five zero-setup submission paths from the Workbench ([`static/index.html`](static/index.html)) and REST API ([`server.py`](server.py)):

| Intake Mode | Endpoint | Limits & Handling |
| --- | --- | --- |
| **Single-File Editor** | `POST /api/runs` (`custom`) | Up to `80,000` chars (`MAX_FILE_CHARS` backend, `50,000` UI counter). Leave `test_solution.py` blank to trigger **Auto Bug Hunter**. |
| **Multi-File / Folder Upload** | `POST /api/runs` (`custom_files`) | Attach or drag-and-drop up to `200` `.py` files/directories; auto-strips shared root folder and configures `PYTHONPATH` for `src/` layouts. |
| **Binary Streaming `.zip`** | `POST /api/runs/upload` | Streams archives up to **`250 MB`** (`MAX_ARCHIVE_BYTES`) directly to disk; extracts up to **`100 MB`** / **`10,000` entries** while stripping `.git`, `.venv`, `node_modules`, `__pycache__`, and binary assets. |
| **Base64 `.zip` Payload** | `POST /api/runs` (`zip`) | Accepts programmatic base64-encoded ZIP payloads up to `250 MB` with identical extraction guards. |
| **Public GitHub URL & Webhook** | `POST /api/runs` (`github`) & `POST /api/webhooks/github` | Accepts `https://github.com/<owner>/<repo>` (and `/tree/<branch>`), streams `HEAD.zip` -> `main` -> `master` -> GitHub API default branch; optional HMAC-SHA256 webhook signature validation. |

---

## Zero-Trust Verification & Confidence Rubric

AegisCI never awards hardcoded or inflated confidence numbers. Every score on the Safety Audit Card is deterministically computed by `_compute_genuine_confidence` in [`agent/nodes.py`](agent/nodes.py) out of **100 points**:

| Dimension | Max Pts | Exact Scoring Rules |
| --- | --- | --- |
| **Integrity & Ground Truth** | **30** | SHA-256 test hashes verified (`+15`) + valid `ast.parse` (`+5`) + passing ground-truth suite (`+10`) or Auto Bug Hunter suite (`+4`). |
| **Suite Execution Coverage** | **25** | `min(25, 10 + passed_tests * 3)` when tests execute cleanly (`-10` penalty, floored at `5`, if scoped only to a sub-suite rather than the full repository). |
| **Adversarial Edge Verification** | **25** | `min(25, 10 + adversarial_verified_count * 5)` when Critic boundary tests compile and pass; `0` if skipped or advisory. |
| **Diff Precision & Convergence** | **20** | **Blast radius:** `1–6` lines (`+12`), `7–18` (`+9`), `19–45` (`+6`), `>45` (`+3`), `0` lines baseline (`+8`) + **convergence:** `0` retries (`+8`), `1` retry (`+4`), `2+` retries (`+1`). |

---

## Multi-Tenant Authentication & Isolated History

Authentication lives on `/login` ([`static/login.html`](static/login.html)) backed by [`agent/user_store.py`](agent/user_store.py) and `server.py`:

- **4 Sign-In Options**:
  1. **Google Sign-In**: Google Identity Services ID token verification (`GOOGLE_CLIENT_ID`), mapped deterministically to `usr_<16hex>`.
  2. **GitHub OAuth**: Authorization code flow (`/api/auth/github/start` -> `/api/auth/github/callback`) with `HttpOnly` CSRF state cookie (`GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`).
  3. **Email & Password**: Salted `hashlib.scrypt(n=16384, r=8, p=1, dklen=32)` stored in `data/auth_accounts.db`.
  4. **Isolated Guest Workspace**: Instant client/header workspace (`X-Aegis-User-ID: usr_<16hex>` or `POST /api/auth/guest`).
- **Signed Sessions**: `aegis_session` cookie signed with HMAC-SHA256 (`SESSION_SECRET`, `7-day` TTL, `HttpOnly`, `SameSite=Lax`, auto-`Secure` behind TLS proxies).
- **Per-User Database Isolation**: Every tenant's runs, diffs, original code/tests, and Deep Research dossiers live strictly inside `data/users/<user_id>.db` (SQLite WAL with `busy_timeout=5000`), inspected and managed via the **My History** tab (`debug_id: dbg_<12hex>`, `research_id: res_<12hex>`). On startup or idle sweeps, stale `RUNNING` sessions from terminated workers reconcile to `INTERRUPTED` / `TIMEOUT`.

---

## Security & Production Hardening

- **Single-File AST Guardrail ([`agent/sandbox_guard.py`](agent/sandbox_guard.py))**: Custom single-file submissions fail `validate_custom_code` immediately if they reference blocked imports (`os`, `subprocess`, `shutil`, `socket`, `ctypes`, `importlib`, `builtins`, `pickle`, `multiprocessing`, `signal`), blocked calls (`eval`, `exec`, `compile`, `__import__`, `open`, `input`), or dunder introspection attributes (`__subclasses__`, `__globals__`, `__code__`, `__closure__`, etc.).
- **Isolated Workspace & Env Controls**: Multi-file repositories, ZIPs, and GitHub archives run inside disposable temp directories while enforcing `MAX_REPO_PY_FILES = 5,000`, `MAX_REPO_FILE_CHARS = 1,000,000`, `Zip-Slip` path checks (`is_relative_to`), secret stripping (`GEMINI_API_KEY` & `GOOGLE_API_KEY` removed from subprocess `env`), and `ALLOW_DEP_INSTALL` gating for external wheel virtualenvs (`data/env_cache`). Without `install_deps`, **Environment Guard** cleanly isolates missing packages (`ESCALATED_ENV_DEPENDENCY`).
- **API & DoS Protections (`server.py`)**: `MAX_CONCURRENT_RUNS = 2`, per-IP sliding-window rate limiting (`RATE_LIMIT_MAX_RUNS` default `20` runs per `600`s), `EMERGENCY_PAUSE` maintenance kill switch (`HTTP 503`), `600s` orphan worker reconciliation, 15-minute orphan workspace reaper (`ORPHAN_WORKSPACE_AGE_SECONDS = 900`), `Cache-Control: no-cache` on static HTML, and strict response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`).

---

## Measured Benchmarks & Live Stress Verification

### 1. Core 5-Case End-to-End Evaluation (`evals/run_evals.py`)

Measured end-to-end results recorded in [`evals/latest_results.md`](evals/latest_results.md) (**5/5 cases passed** in **76.43s**):

| Case | Outcome | Final Status | Target File | Retries | Critic | Test Guard | Confidence | Memory Hits | Duration (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `multi_file_checkout (approve)` | PASS | `HEALED` | `utils/discounts.py` | 0 | PASSED | VERIFIED | 94 | 0 | 16.23 |
| `zero_division (approve)` | PASS | `HEALED` | `calculator.py` | 0 | PASSED | VERIFIED | 100 | 1 | 13.95 |
| `off_by_one (approve)` | PASS | `HEALED` | `pricing.py` | 0 | PASSED | VERIFIED | 100 | 2 | 16.94 |
| `unfixable_escalation` | PASS | `ESCALATED_MAX_RETRIES` | `impossible.py` | 3 | N/A | N/A | - | 3 | 18.88 |
| `zero_division (reject)` | PASS | `REJECTED_BY_HUMAN` | `calculator.py` | 0 | PASSED | VERIFIED | 100 | 3 | 10.39 |

### 2. Multi-Bug 100 MB Archive & Isolated ML Stack Runs

- **100.01 MB Multi-Module Monorepo (`aegis-python-buggy-100mb.zip`)**: Streamed upload completed in **1.24s** (`POST /api/runs/upload`), sequentially repaired all **8 separate buggy source modules** (`parser.py`, `metrics.py`, `rate_limiter.py`, `invoice.py`, `lru.py`, `stock.py`, `discounts.py`, `pagination.py`), passed Critic SHA-256 verification and `3` adversarial edge-case tests, and passed all **12 pytest assertions in 0.15s** — **`HEALED` (`91/100` Confidence) in 61.73s end-to-end**.
- **Isolated ML Stack Verification (`FraudShield-AI`, `install_deps=true`)**: Provisioned and reused an isolated Python 3.12 virtualenv (`py312_02dc93a547864946`, **21 packages** including `catboost`, `lightgbm`, `duckdb`, `polars`, `sqlalchemy`) cleanly passing all **52/52 pytest tests** (`ALREADY_PASSED`, Score **71/100**, **48.15s**).

### 3. 36 Popular GitHub Python Repositories (`evals/run_github_benchmarks.py`)

Live end-to-end stress test against 36 widely used public Python repositories via `POST /api/runs`, recorded in [`evals/github_benchmark_results.md`](evals/github_benchmark_results.md):

- **36 GitHub repositories tested** live in **706.6s** cumulative run time with **0 unhandled pipeline crashes**.
- **9 Passed / Healed** (**`dbader/schedule`** live-healed `schedule/__init__.py` at **79/100**, plus **8** baseline green repositories including **`pallets/click`** with **2,597** passing tests and **`jmespath/jmespath.py`** with **991** passing tests) — **5,103 sandbox tests verified** at **68.6/100** average confidence.
- **19 isolated cleanly by Environment Guard (`ESCALATED_ENV_DEPENDENCY`)** in **0.69s–59.1s** (e.g. `tiangolo/fastapi` across `1,243` `.py` / `572` test files in **9.35s**, `pydantic/pydantic` across `3,163` `.py` files in **12.25s**, `pallets/flask` in **3.79s**).
- **7 bounded escalations** (`ESCALATED_MAX_RETRIES` / `ESCALATED_TIME_BUDGET` honoring the 90s budget) and **1 resource guardrail rejection** (`psf/black` `HTTP_400`: `profiling/dict_huge.py` exceeds `1,000,000` chars).

<details>
<summary>View Full 36-Repository Benchmark Table (evals/github_benchmark_results.md)</summary>

| # | Repository | Category | Outcome | Score | Tests Passed | .py / Test Files | Elapsed (s) | Summary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `tiangolo/fastapi` | Web Framework | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 1243 / 572 | 9.35 | Escalated: protected test file imports an uninstalled external package |
| 2 | `pallets/flask` | Web Framework | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 83 / 27 | 3.79 | Escalated: protected test file imports an uninstalled external package |
| 3 | `psf/requests` | HTTP Client | `ESCALATED_TIME_BUDGET` | - | 0 | 37 / 9 | 140.41 | Escalated: 90s time budget exceeded after 2 retries |
| 4 | `psf/black` | Code Formatter | `HTTP_400` | - | 0 | 0 / 0 | 4.31 | File 'profiling/dict_huge.py' exceeds 1,000,000 characters. |
| 5 | `Textualize/rich` | Terminal UI | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 212 / 63 | 7.2 | Escalated: protected test file imports an uninstalled external package |
| 6 | `fastapi/typer` | CLI Framework | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 643 / 215 | 59.1 | Escalated: protected test file imports an uninstalled external package |
| 7 | `pydantic/pydantic` | Data Validation | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 3163 / 260 | 12.25 | Escalated: protected test file imports an uninstalled external package |
| 8 | `pytest-dev/pytest` | Test Framework | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 274 / 123 | 14.89 | Escalated: protected test file imports an uninstalled external package |
| 9 | `encode/httpx` | Async HTTP | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 60 / 31 | 11.06 | Escalated: protected test file imports an uninstalled external package |
| 10 | `encode/starlette` | ASGI Toolkit | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 84 / 31 | 6.86 | Escalated: protected test file imports an uninstalled external package |
| 11 | `encode/uvicorn` | ASGI Server | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 84 / 24 | 9.94 | Escalated: protected test file imports an uninstalled external package |
| 12 | `urllib3/urllib3` | HTTP Pool | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 83 / 31 | 7.2 | Escalated: protected test file imports an uninstalled external package |
| 13 | `pallets/click` | CLI Framework | `ALREADY_PASSED` | 71/100 | 2597 | 91 / 43 | 12.23 | No patch needed; 2597 test(s) green (Score: 71/100) |
| 14 | `pallets/jinja` | Templating | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 60 / 24 | 1.37 | Escalated: protected test file imports an uninstalled external package |
| 15 | `pallets/werkzeug` | WSGI Utility | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 142 / 27 | 5.37 | Escalated: protected test file imports an uninstalled external package |
| 16 | `pallets/markupsafe` | HTML Escaping | `ALREADY_PASSED` | 71/100 | 39 | 12 / 5 | 1.91 | No patch needed; 39 test(s) green (Score: 71/100) |
| 17 | `pallets/itsdangerous` | Crypto Signing | `ALREADY_PASSED` | 61/100 | 66 | 15 / 5 | 4.71 | No patch needed; 66 test(s) green (Score: 61/100) |
| 18 | `tqdm/tqdm` | Progress Bar | `ESCALATED_MAX_RETRIES` | - | 0 | 64 / 20 | 25.03 | Escalated: failed after 3 retries |
| 19 | `Delgan/loguru` | Logging | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 176 / 51 | 1.85 | Escalated: protected test file imports an uninstalled external package |
| 20 | `theskumar/python-dotenv` | Env Config | `ESCALATED_MAX_RETRIES` | - | 31 | 20 / 10 | 48.4 | Escalated: failed after 3 retries |
| 21 | `marshmallow-code/marshmallow` | Serialization | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 38 / 15 | 5.27 | Escalated: protected test file imports an uninstalled external package |
| 22 | `more-itertools/more-itertools` | Itertools | `ALREADY_PASSED` | 71/100 | 779 | 7 / 2 | 20.1 | No patch needed; 779 test(s) green (Score: 71/100) |
| 23 | `pypa/packaging` | Packaging | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 81 / 35 | 12.54 | Escalated: protected test file imports an uninstalled external package |
| 24 | `chardet/chardet` | Encoding Detect | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 123 / 58 | 4.19 | Escalated: protected test file imports an uninstalled external package |
| 25 | `astanin/python-tabulate` | Table Format | `ALREADY_PASSED` | 71/100 | 323 | 13 / 8 | 8.76 | No patch needed; 323 test(s) green (Score: 71/100) |
| 26 | `bottlepy/bottle` | Micro Web | `ESCALATED_MAX_RETRIES` | - | 0 | 30 / 25 | 45.96 | Escalated: failed after 3 retries |
| 27 | `dbader/schedule` | Job Scheduler | `HEALED` | 79/100 | 40 | 4 / 1 | 89.8 | Applied patch to schedule/__init__.py, verified pytest, saved to memory |
| 28 | `tartley/colorama` | ANSI Colors | `ALREADY_PASSED` | 71/100 | 42 | 23 / 5 | 1.01 | No patch needed; 42 test(s) green (Score: 71/100) |
| 29 | `jd/tenacity` | Retry Library | `ALREADY_PASSED` | 61/100 | 179 | 20 / 6 | 4.99 | No patch needed; 179 test(s) green (Score: 61/100) |
| 30 | `arrow-py/arrow` | Date/Time | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 21 / 7 | 0.69 | Escalated: protected test file imports an uninstalled external package |
| 31 | `agronholm/anyio` | Async Compat | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 194 / 29 | 1.16 | Escalated: protected test file imports an uninstalled external package |
| 32 | `hynek/structlog` | Structured Log | `ESCALATED_ENV_DEPENDENCY` | - | 0 | 48 / 18 | 10.29 | Escalated: protected test file imports an uninstalled external package |
| 33 | `jmespath/jmespath.py` | JSON Query | `ALREADY_PASSED` | 61/100 | 991 | 19 / 7 | 5.74 | No patch needed; 991 test(s) green (Score: 61/100) |
| 34 | `mahmoud/boltons` | Stdlib Utils | `ESCALATED_MAX_RETRIES` | - | 0 | 66 / 30 | 40.03 | Escalated: failed after 3 retries |
| 35 | `python-hyper/h11` | HTTP/1.1 State | `ESCALATED_MAX_RETRIES` | - | 0 | 31 / 9 | 26.12 | Escalated: failed after 3 retries |
| 36 | `jawah/charset_normalizer` | Charset Detect | `ESCALATED_MAX_RETRIES` | - | 16 | 39 / 15 | 42.72 | Escalated: failed after 3 retries |

</details>

---

## Quick Start & CLI

### Local Setup (Windows PowerShell / POSIX)

```powershell
# 1. Create virtual environment and install pure-Python dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configure your Gemini API key (and optional OAuth secrets)
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here

# 3. Launch AegisCI Workbench
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000 --proxy-headers
```

Open `http://127.0.0.1:8000` (or sign in at `http://127.0.0.1:8000/login`):
- Tabs: **Workbench**, **My History** (tenant SQLite browser & diff inspector), **Fix Memory**, **API & CLI** (`/docs` Swagger).
- Keyboard shortcuts in Workbench: `R` Run Healer · `A` Approve & Apply · `X` Reject & Escalate.

### CLI & Automated Evaluation Runners

```powershell
# Pause-and-resume CLI workflow on root buggy_math.py
.\.venv\Scripts\python.exe run_agent.py --reset
.\.venv\Scripts\python.exe -u run_agent.py --thread-id demo-1
.\.venv\Scripts\python.exe -u run_agent.py --resume approve --thread-id demo-1

# Run full 5-case evaluation suite (updates evals/latest_results.md)
.\.venv\Scripts\python.exe -u evals\run_evals.py

# Run 36-repo GitHub benchmark suite against running local server
.\.venv\Scripts\python.exe -u evals\run_github_benchmarks.py --resume
```

---

## Environment Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Google GenAI API key used by Bug Hunter, Researcher, Patcher, and Critic |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary structured-output model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.1-flash-lite` | Automatic failover model on 429/timeout/parse errors |
| `PORT` | `8000` | Uvicorn listening port |
| `ALLOW_DEP_INSTALL` | `true` *(or `false` on shared hosts)* | Allows opt-in per-repo isolated virtualenv creation in `data/env_cache/` (`install_deps=true`) |
| `AEGIS_DATA_DIR` | `data` | Root directory for per-user SQLite DBs (`data/users/`), `env_cache/`, and `auth_accounts.db` |
| `FIX_MEMORY_DB` | `fix_memory.db` | Global Episodic Fix Memory SQLite path |
| `RATE_LIMIT_MAX_RUNS` | `20` | Sliding-window max runs per IP per `600s` |
| `EMERGENCY_PAUSE` | `false` | When `true`, returns `HTTP 503` on new run submissions |
| `SESSION_SECRET` | *(ephemeral random)* | Persistent HMAC signing key for `aegis_session` cookies |
| `GOOGLE_CLIENT_ID` | *(optional)* | Enables Google Identity Services sign-in on `/login` |
| `GITHUB_CLIENT_ID` / `GITHUB_CLIENT_SECRET` | *(optional)* | Enables GitHub OAuth sign-in on `/login` |
| `GITHUB_WEBHOOK_SECRET` | *(optional)* | Enforces `X-Hub-Signature-256` verification on `POST /api/webhooks/github` |
| `AEGIS_DOMAIN` | *(prod Caddy only)* | Domain used by [`deploy/Caddyfile`](deploy/Caddyfile) for automatic HTTPS (e.g. `<ip>.sslip.io`) |

---

## API & Webhook Reference

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Serves the AegisCI Workbench UI ([`static/index.html`](static/index.html)) |
| `/login` | `GET` | Serves multi-provider sign-in / registration UI ([`static/login.html`](static/login.html)) |
| `/api/health` | `GET` | Returns `{status, active_runs, max_concurrent_runs, paused}` |
| `/api/scenarios` | `GET` | Lists built-in demo suites with source & test code previews |
| `/api/memory` | `GET` | Lists recent approved lessons from `fix_memory.db` |
| `/api/benchmarks/github` | `GET` | Returns stored 36-repo benchmark summary & catalog metadata |
| `/api/runs` | `POST` | Starts a healing run (`scenario_id` = `custom`, `zip`, `github`, or demo ID) |
| `/api/runs/upload` | `POST` | Binary-streaming `.zip` repository upload up to `250 MB` (`?install_deps=true\|false`) |
| `/api/webhooks/github` | `POST` | Launches GitHub healing run from repository webhook payload (+ optional HMAC check) |
| `/api/runs/{thread_id}/stream` | `GET` | SSE stream of live node telemetry, research dossier, safety report, and diff |
| `/api/runs/{thread_id}/decision` | `POST` | Submits HITL decision (`{"decision": "approve" \| "reject"}`) to resume SQLite checkpoint |
| `/api/runs/{thread_id}/cancel` | `POST` | Cancels a paused `PAUSED_FOR_APPROVAL` run cleanly |
| `/api/history` | `GET` / `DELETE` | Lists or clears all `debug_id` sessions in the authenticated/guest user's DB |
| `/api/debug/{debug_id}` | `GET` / `DELETE` | Fetches or deletes full code/diff/dossier details for a specific `debug_id` |
| `/api/auth/me` | `GET` | Returns active auth provider, OAuth availability, and resolved `user_id` |
| `/api/auth/signup` / `login` | `POST` | Email & scrypt password account registration and sign-in |
| `/api/auth/google` / `guest` / `logout` | `POST` | Google GIS token exchange, isolated guest session creation, and sign-out |
| `/api/auth/github/start` / `callback` | `GET` | GitHub OAuth 2.0 authorization redirect and callback |

---

## Project Structure

```text
├── agent/
│   ├── benchmarks.py          # 36 popular GitHub Python repo catalog & summary helpers
│   ├── engine.py              # Pure-Python StateGraph, InterruptSignal, Command & SqliteCheckpointer
│   ├── env_manager.py         # Manifest extractors (PEP 621/735, Poetry, AST setup.py) & LRU py3.12 env cache
│   ├── graph.py               # Compiled 7-stage graph, sequential multi-bug loop & 180s time budget
│   ├── memory.py              # Global SQLite Episodic Fix Memory (fix_memory.db)
│   ├── nodes.py               # Triage, Bug Hunter, Researcher, Patcher, Verifier, Critic, Approval, Finalize
│   ├── sandbox_guard.py       # Single-file AST guard & multi-file UTF-8 / count / size validators
│   ├── schemas.py             # Pydantic v2 schemas (TriageReport, CombinedResearchDossier, FixProposal, AdversarialAudit)
│   ├── state.py               # TypedDict AgentState shared across all graph nodes
│   ├── tools.py               # Traversal-safe repo scanner, search & SHA-256 test hasher
│   └── user_store.py          # Per-user SQLite DB isolation (usr_<16hex>, dbg_<12hex>, res_<12hex>) & scrypt auth
├── demos/
│   ├── multi_file_checkout/   # 5-file microservice demo (cart, tax, discounts, checkout, tests)
│   ├── off_by_one/            # Bulk pricing threshold off-by-one bug demo
│   ├── unfixable_escalation/  # Contradictory spec escalation demo
│   └── zero_division/         # Zero-division exception handling demo
├── deploy/
│   ├── Caddyfile              # Automatic HTTPS reverse proxy with SSE flush_interval -1
│   └── oracle-bootstrap.sh    # Idempotent Oracle Cloud Ubuntu 24.04 ARM64 firewall & Docker setup
├── evals/
│   ├── latest_results.md      # Measured 5/5 core evaluation report
│   ├── run_evals.py           # Automated 5-case end-to-end eval runner
│   ├── github_benchmark_results.md # Measured 36-repo GitHub benchmark report
│   └── run_github_benchmarks.py    # 36-repo GitHub benchmark harness
├── static/
│   ├── index.html             # AegisCI Verification Studio (Live Workbench, Capabilities, History, Fix Memory & API)
│   └── login.html             # Multi-provider enterprise sign-in page (/login)
├── .github/workflows/
│   └── deploy-oracle.yml      # GitHub Actions CI compile/guardrail check & Oracle CD deployment
├── server.py                  # FastAPI backend, streaming uploads, OAuth/scrypt auth & SSE orchestrator
├── run_agent.py               # CLI entry point with SQLite checkpoint pause/resume
├── fixer.py                   # Standalone Step 2 single-file auto-fixer prototype
├── buggy_math.py / test_math.py / buggy_math_broken.py # Root CLI demo target & pytest suite
├── Dockerfile                 # Non-root container image (appuser on python:3.12-slim)
├── docker-compose.yml         # Local containerized runtime with persisted ./data volume
├── docker-compose.prod.yml    # Production container + Caddy automatic HTTPS proxy
├── deploy.ps1                 # Windows tar/scp/ssh one-command deployment script to OCI
├── render.yaml                # Render free-tier Docker blueprint (/api/health check)
├── requirements.txt           # Zero-bloat pure-Python dependencies (7 packages)
└── .env.example               # Template for Gemini & OAuth configuration
```

---

## Cloud & Production Deployment

- **Local Container (`docker-compose.yml`)**:
  ```bash
  docker compose up -d --build
  ```
- **Production Stack with Automatic HTTPS (`docker-compose.prod.yml` + `deploy/Caddyfile`)**:
  Set `AEGIS_DOMAIN` in `.env` (e.g., `<public-ip>.sslip.io` or custom domain) and launch Caddy (`flush_interval -1` for SSE streaming) alongside AegisCI:
  ```bash
  bash deploy/oracle-bootstrap.sh
  ```
- **Windows One-Shot OCI Push (`deploy.ps1`)**:
  ```powershell
  .\deploy.ps1 -ServerIp <ORACLE_PUBLIC_IP>
  ```
- **Render Deployment (Live):** Pre-configured non-root Docker deploy via [`render.yaml`](render.yaml) (`healthCheckPath: /api/health`, live at [https://autonomous-ci-healer.onrender.com](https://autonomous-ci-healer.onrender.com)); add `GEMINI_API_KEY`, `SESSION_SECRET`, `GOOGLE_CLIENT_ID`, and `GITHUB_CLIENT_ID` / `GITHUB_CLIENT_SECRET` in Render Environment Variables for full production OAuth.
- **GitHub Actions CI/CD (`.github/workflows/deploy-oracle.yml`):** Every push to `main` runs `python -m compileall` and deterministic AST/SHA-256 guardrail assertions (`ci-verify`) cleanly. Optional Oracle Cloud SSH deployment (`cd-deploy-oracle`) runs when triggered via `workflow_dispatch` or when repository variable `ORACLE_DEPLOY_ENABLED` is `'true'`.
