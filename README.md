# llm-eval-harness

A command-line tool that runs a set of prompts, written in one YAML file, against several LLMs and writes a report comparing them on accuracy, cost and latency.

It exists to make "which model should we use for this task?" a repeatable comparison: the prompts and the pass conditions are in a file under version control, and every model gets the same inputs. A mock provider that answers from fixed rules is included, so the whole pipeline runs and is tested with no API key and no network.

## How it works

```
suite.yaml
    |
config.py        parse and validate (bad regex, duplicate ids, missing judge)
    |
runner.py        for each model, for each case:
    |                provider.complete(model, prompt, system)  -> text, tokens, stop reason
    |                scoring.score(case, text)                 -> pass / fail / error
    |                (a judge check makes one more call, to the judge model)
    |
report.py        Markdown + HTML        stats.py: Wilson interval, percentiles
    |
reports/report.md, report.html, results.json
```

Every case goes to every model through a provider adapter. There are three: `anthropic` (official SDK), `openai_compatible` (any server with a `/chat/completions` endpoint) and `mock`. Each reply is scored with one of four checks:

- `exact`: the reply equals the expected text after trimming and collapsing whitespace.
- `contains`: the expected text appears in the reply.
- `regex`: the pattern matches somewhere in the reply.
- `judge`: a second model reads the question, a rubric and the reply, and answers PASS or FAIL.

The runner records wall-clock latency and the token counts the provider reports, and turns tokens into a cost using the prices in the suite file.

The summary table has, per model: cases passed, accuracy with a 95% Wilson score interval, error count, p50 and p95 latency, token totals and total cost. The interval is Wilson because suites are small. With 12 cases the textbook normal-approximation interval is too narrow near 0% or 100%, and it has zero width when a model passes everything.

| File | Job |
| --- | --- |
| `src/llm_eval_harness/config.py` | Suite file to dataclasses, with validation |
| `src/llm_eval_harness/providers/base.py` | The `Provider` interface: one method, `complete()` |
| `src/llm_eval_harness/providers/*.py` | The three adapters |
| `src/llm_eval_harness/scoring.py` | The four checks and the judge prompt |
| `src/llm_eval_harness/runner.py` | The loop, timing, cost, per-model summary |
| `src/llm_eval_harness/stats.py` | Wilson interval and nearest-rank percentile |
| `src/llm_eval_harness/report.py` | Markdown and HTML output |
| `src/llm_eval_harness/cli.py` | `llm-eval validate` and `llm-eval run` |

Design decisions:

- A failed API call is recorded as an `error` for that case and the run continues. Errors count against accuracy and are also shown in their own column, so a rate-limited model is not mistaken for a wrong one.
- A judge reply that does not start with PASS or FAIL is an `error`, not a fail, so a misbehaving judge is visible and does not silently lower a score.
- Judge calls are costed separately and are not added to the cost of the model being tested.
- Calls are made one at a time. Running them in parallel would make the suite faster but would also change the latency being measured.
- API keys are checked when the adapters are built, before the first call, so a missing key does not produce a report full of errors.
- The Anthropic adapter does not send sampling parameters such as `temperature` (current Claude models reject or restrict them) and does not turn on refusal fallbacks. A fallback would mean a row labelled with one model was partly answered by another. A refusal is recorded as a wrong answer with stop reason `refusal`.

### Suite file

```yaml
name: my-suite
system: "Answer briefly."            # optional, sent with every case

models:
  - name: claude-haiku-5-5           # label in the report, defaults to `model`
    provider: anthropic              # anthropic | openai_compatible | mock
    model: claude-haiku-5-5          # id sent to the provider
    pricing: {input_per_mtok: 0.10, output_per_mtok: 0.50}   # USD per million tokens, optional
    options: {effort: low}           # provider-specific

judge:                               # only needed if a case uses a judge check
  provider: anthropic
  model: claude-opus-5-5

cases:
  - id: capital-france
    prompt: "What is the capital of France? Answer with the city name only."
    expect: {type: exact, value: "Paris"}
  - id: idempotent
    prompt: "In one sentence, what does it mean for an HTTP method to be idempotent?"
    expect: {type: judge, rubric: "Passes if it says repeating the request has the same effect as making it once."}
```

`exact`, `contains` and `regex` accept `ignore_case: true`.

Provider options:

| Provider | Options |
| --- | --- |
| `anthropic` | `max_tokens` (default 16000), `effort` (`low` to `max`), `api_key_env` (default `ANTHROPIC_API_KEY`) |
| `openai_compatible` | `base_url` (default `https://api.openai.com/v1`), `api_key_env` (default `OPENAI_API_KEY`, `null` for servers that need no key), `max_tokens`, `timeout` |
| `mock` | `rules` (list of `contains` / `reply`, first match wins), `default_reply` |

Prices are typed into the suite file by hand. The ones in `examples/claude_suite.yaml` are Anthropic's list prices as of November 2026; check the provider's pricing page before relying on a cost figure.

## How to run

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Offline demo, no key needed
llm-eval validate examples/mock_suite.yaml
llm-eval run examples/mock_suite.yaml --out reports/mock
```

The run writes `report.md`, `report.html` and `results.json` to `reports/mock/`.

To run against real models, put the key in the environment first:

```bash
cp .env.example .env        # fill in the key you need
set -a; source .env; set +a

llm-eval run examples/claude_suite.yaml --out reports/claude
llm-eval run examples/claude_suite.yaml --out reports/haiku --models claude-haiku-5-5
```

Other flags: `--min-accuracy 0.8` makes the command exit with status 1 if any model is below that pass rate, for use in CI (the value is a fraction from 0 to 1). `--quiet` hides per-case progress.

## Tests

```bash
pytest
ruff check .
```

82 tests pass on Python 3.13.9 on macOS. None of them needs a key or the network:

- The Anthropic adapter is tested with a stand-in client object, which checks the request it builds, how it reads the response blocks, the refusal case and the mapping of SDK exceptions.
- The OpenAI-compatible adapter is tested with `httpx.MockTransport`, which answers the HTTP request in-process.
- The runner is tested with a scripted provider and a fake clock, so latency and cost assertions are exact.
- One end-to-end test runs `examples/mock_suite.yaml` twice and checks that both runs give identical results.

`.github/workflows/tests.yml` runs lint, the tests and the mock suite on Python 3.11 and 3.15. Both jobs passed on 20 December 2026.

## Results

The only run so far is the offline demo. Both "models" in it are the mock provider answering from rules written in `examples/mock_suite.yaml`, including the deliberate mistakes. The token counts are word counts and the prices are made up. The run shows that the pipeline works end to end and measures no real model.

Command:

```bash
llm-eval run examples/mock_suite.yaml --out examples/reports/mock_demo --quiet
```

Output, from `examples/reports/mock_demo/report.md`:

| Model | Passed | Accuracy | 95% CI | Errors | Input tokens | Output tokens | Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mock-strong | 10/12 | 83.3% | 55.2% to 95.3% | 0 | 255 | 53 | $0.001560 |
| mock-weak | 6/12 | 50.0% | 25.4% to 74.6% | 0 | 255 | 40 | $0.000114 |

The judge made 4 calls. Latency was under 0.1 ms per call because the mock returns immediately, so those columns say nothing here.

The table does show two things about the tool itself. The two intervals overlap (55.2% to 95.3% against 25.4% to 74.6%), so 12 cases are not enough to separate a 10/12 model from a 6/12 one with any confidence. And `exact` is strict: `mock-strong` fails `capital-france` for answering `Paris.` with a full stop, and fails `json-object` for wrapping the JSON in a code fence. Real models do both.

The full sample report, with the per-case table and the failure list, is in `examples/reports/mock_demo/`.

## Not run yet

| What | What it needs |
| --- | --- |
| `examples/claude_suite.yaml` against the Anthropic API (`claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) | `ANTHROPIC_API_KEY` and a small spend: 36 model calls plus 6 judge calls. The adapter has only been tested against a stand-in client, never the live API. |
| `examples/openai_compatible_suite.yaml` | An OpenAI key, or a local server that speaks the same API, and a real model id in the file. The adapter has only been tested against an in-process fake server. |
| The judge check with a real model | A key for the judge model. With the mock, the judge is a substring match, so nothing is known yet about how well the rubric prompt works. |
| Python 3.12 to 3.14 | The tests have only been run on 3.11 and 3.15 (GitHub Actions) and 3.13.9 (locally). |

There are no real-model numbers anywhere in this repository until the first two rows are done.

## Limitations

- Single-turn text prompts only. No conversations, tools, images or streaming.
- Each case runs once per model. Model output varies between calls, so one run is one sample; there is no repeat option and no variance estimate.
- The Wilson interval treats cases as independent and equally weighted. Twelve near-identical arithmetic questions would look like more evidence than they are.
- The judge is one model call with one rubric. Its agreement with human grading has not been measured, and a judge from the same model family as the model under test may be lenient towards it.
- Prices are entered by hand and do not cover cached-token or batch rates. For Claude models, output tokens include thinking tokens, so cost depends on the `effort` setting.
- Latency is total time for a non-streaming call, measured from one machine, sequentially. It includes network time and SDK retries, and says nothing about time to first token.
- No retry logic beyond what the Anthropic SDK does by default. The OpenAI-compatible adapter does not retry at all.
- The mock provider counts words, not tokens.

## Next steps

- Run the Claude suite and replace the mock table above with real numbers.
- Add `repeats: n` per case and report the pass rate per case, to see how stable each model is.
- Check the judge against a few dozen hand-graded answers and report the agreement.
- Add a paired comparison between two models on the same cases (McNemar's test), which is a better question to ask than whether two intervals overlap.
- Optional concurrency for accuracy-only runs where latency does not matter.

## License

MIT. See `LICENSE`.
