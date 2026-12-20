# Eval report: mock-demo

Run started 2026-12-20T09:57:00+00:00 (UTC).

## Summary

| Model | Passed | Accuracy | 95% CI | Errors | p50 latency | p95 latency | Input tokens | Output tokens | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mock-strong | 10/12 | 83.3% | 55.2% to 95.3% | 0 | 0.00 ms | 0.01 ms | 255 | 53 | $0.001560 |
| mock-weak | 6/12 | 50.0% | 25.4% to 74.6% | 0 | 0.00 ms | 0.00 ms | 255 | 40 | $0.000114 |

Accuracy is passed cases over all cases; an errored call counts as not passed. The interval is a Wilson score interval. Latency is wall-clock time per call.

Judge model: mock-judge, 4 calls, cost $0.000539 (not included in the table above).

## Results by case

| Case | mock-strong | mock-weak |
| --- | --- | --- |
| capital-france | FAIL | pass |
| arithmetic-sum | pass | pass |
| arithmetic-product | pass | FAIL |
| chemical-symbol | pass | FAIL |
| http-status | pass | pass |
| largest-planet | pass | FAIL |
| python-keyword | pass | pass |
| iso-date | pass | FAIL |
| json-object | FAIL | FAIL |
| hex-colour | pass | pass |
| idempotent | pass | FAIL |
| binary-search | pass | pass |

## Failures and errors

### mock-strong / capital-france (FAIL)

- Expected: `exact: Paris`
- Got: `'Paris.'`

### mock-strong / json-object (FAIL)

- Expected: `regex: ^\s*\{\s*"ok"\s*:\s*true\s*\}\s*$`
- Got: ````'```json\n{"ok": true}\n```'````

### mock-weak / arithmetic-product (FAIL)

- Expected: `exact: 144`
- Got: `'124'`

### mock-weak / chemical-symbol (FAIL)

- Expected: `exact: Au`
- Got: `'Ag'`

### mock-weak / largest-planet (FAIL)

- Expected: `contains: jupiter (ignore case)`
- Got: `'Saturn'`

### mock-weak / iso-date (FAIL)

- Expected: `regex: ^\s*2024-03-03\s*$`
- Got: `'03/03/2024'`

### mock-weak / json-object (FAIL)

- Expected: `regex: ^\s*\{\s*"ok"\s*:\s*true\s*\}\s*$`
- Got: `'Sure! {"ok": true}'`

### mock-weak / idempotent (FAIL)

- Expected: `judge rubric: Passes if it says that making the same request several times leaves the server in the same state as making it once.`
- Got: `'An idempotent method is one whose response can be cached.'`
- Detail: judge: FAIL The answer does not meet the rubric.
