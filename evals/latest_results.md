# Evaluation Benchmark Results

Summary: **5/5 cases passed** in **76.43s**.

| Case | Outcome | Final Status | Target File | Retries | Critic | Test Guard | Confidence | Memory Hits | Duration (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multi_file_checkout (approve) | PASS | `HEALED` | `utils/discounts.py` | 0 | PASSED | VERIFIED | 94 | 0 | 16.23 |
| zero_division (approve) | PASS | `HEALED` | `calculator.py` | 0 | PASSED | VERIFIED | 100 | 1 | 13.95 |
| off_by_one (approve) | PASS | `HEALED` | `pricing.py` | 0 | PASSED | VERIFIED | 100 | 2 | 16.94 |
| unfixable_escalation | PASS | `ESCALATED_MAX_RETRIES` | `impossible.py` | 3 | N/A | N/A | - | 3 | 18.88 |
| zero_division (reject) | PASS | `REJECTED_BY_HUMAN` | `calculator.py` | 0 | PASSED | VERIFIED | 100 | 3 | 10.39 |
