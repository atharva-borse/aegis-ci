# 36 Popular GitHub Python Repositories Benchmark

Summary: **36 GitHub repositories tested** live through AegisCI (`POST /api/runs`) in **706.6s** — **9** Passed/Healed (1 healed, 8 baseline green), **19** cleanly isolated by Environment Guard, **5,103** sandbox tests verified, average score **68.6/100**.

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
