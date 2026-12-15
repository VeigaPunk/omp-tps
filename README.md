# omp-tps

`omp-tps` measures the chat-model service that actually reaches your machine through OMP, the
`omp` coding-agent CLI. It reports time to first token (TTFT), whole-request throughput, decode
throughput, and projected end-to-end response times. It also puts the model catalog's disclosed
properties beside the model, effort, endpoint, and token properties reflected by the endpoint.

The numbers come from requests made with your own OMP configuration, network, and account. They
are not provider-published figures and do not depend on a provider disclosing its serving rate.

> **Cost warning.** A live run sends real requests and consumes provider quota. The default is
> five requests per model, each asking for about 600 words with a 2048-token output cap. Use
> `omp-tps --dry-run` first; it sends no inference request and costs nothing.

## Requirements

- Python 3.10 or newer. There are no third-party runtime dependencies.
- The `omp` CLI on `PATH`, configured with the providers to measure.
- OMP 19.6.0 for the served-capture behavior described below. Throughput measurement uses OMP's
  documented JSON bench output; the capture switch is undocumented and may differ in other OMP
  versions. A missing or unreadable capture does not invalidate the throughput measurements.

The tool invokes only `omp models --json`, `omp config get ... --json`, `omp --version`, and
`omp bench ... --json`. It does not make direct HTTP requests to providers.

## Install

From a checkout:

```sh
uv tool install .
omp-tps --help
```

For development, use `uv tool install --editable .` instead. The package also supports
`python -m omp_tps` when its `src` directory is on `PYTHONPATH`.

## Quick start

Preview the configured scope, then run two probes for one exact catalog selector:

```sh
omp-tps --dry-run
omp-tps --quick provider/model
```

`--quick` is exactly `--probes 2`. Markdown goes to stdout and progress goes to stderr, so the
report can be saved without the progress messages:

```sh
omp-tps --quick provider/model > results.md
```

Other common forms are:

```sh
omp-tps --probes 3 provider/id:low other/id
omp-tps --all                         # every available OMP chat model
omp-tps --json provider/model         # machine-readable report
omp-tps --no-served provider/model    # throughput only; no endpoint capture
```

`--probes` accepts an integer from 1 through 20 and defaults to 5. Combining `--quick` with
`--probes` is a usage error. `--all` and explicit selectors cannot be combined. `--json` and
`--dry-run` cannot be combined because dry-run output retains its original tab-separated format.

## A real sample

The following is one probe from an actual run with OMP 19.6.0. One probe keeps the example short;
the normal report uses the selected probe count and medians. Values vary with time, account,
network, and provider load.

```text
$ PYTHONPATH=src python3 -m omp_tps --probes 1 opencode-go/deepseek-v4.1-flash:max
Run: 2026-12-15 00:02:14 UTC | omp: omp/19.6.0 | Probes per model: 1 | Max output tokens: 2048
| Model | Ctx | Reasoning | TTFT (s) | TPS | Decode TPS | E2E 800 toks (s, est.) | E2E 2000 toks (s, est.) | OK |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `opencode-go/deepseek-v4.1-flash` | 1M | max | 1.11 | 105.91 | 112.37 | 8.23 | 18.91 | 1/1 |

Disclosed versus served:

| Model | Disclosed name | Ctx | Max tokens | Thinking | Input | Endpoint | Wire model | Reported model | System fingerprint | Wire effort | Reasoning tokens | Output tokens (median) | Flags |
|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---:|---:|---|
| `opencode-go/deepseek-v4.1-flash` | DeepSeek V4.1 Flash 1214 | 1M | 384000 | low, high, max | text, image | https://opencode.ai/inference/go/v1/chat/completions | deepseek-v4.1-flash | deepseek-v4.1-flash | — | max | yes | 2048 | — |
```

The first line is the run metadata: UTC timestamp, local OMP version, probes per model, and the
maximum output tokens requested. It contains no machine or account identity.

## Throughput table

Each model receives sequential probes. Every probe is a fresh `omp bench` process with
`--runs 1 --par 1 --profile chat --max-tokens 2048 --service-tier none` and the same prompt, which
asks for about 600 words of plain prose on B-tree insertion. Each TTFT therefore includes process,
connection, and request setup; this is the service observed by a local caller, not an isolated
server-side decode benchmark.

Every numeric column is the median over the valid probes counted in OK.

| Column | Meaning |
|---|---|
| Model | Exact OMP catalog selector. |
| Ctx | Catalog `contextWindow`; `—` when OMP does not disclose a positive integer. |
| Reasoning | Effort reported by OMP for the bench call. OMP may clamp the requested value to the model's supported ladder. |
| TTFT (s) | Request start to the first streamed token. If nothing streams, OMP reports the whole response time here. |
| TPS | OMP's `tokensPerSecond`: output tokens divided by whole-request time. Output counts can include hidden reasoning tokens. |
| Decode TPS | OMP's `generationTps`: output tokens divided by time after the first token. Only trusted streamed probes contribute. |
| E2E 800 / 2000 toks (s, est.) | A projection, not another request: `TTFT + N / decode TPS` for a trusted streamed probe, or `N / TPS` for buffered and inflated probes. The cell is the median of the per-probe projections. |
| OK | Valid probes out of the selected count, with `buffered` and/or `inflated` when applicable. |

### Why the numbers can be trusted

- **Valid probes only.** A valid probe succeeded and has positive, finite TTFT, duration, and TPS,
  plus a finite non-negative decode rate. OMP writes TTFT 0 when it cannot measure it; those
  probes are invalid rather than averaged in.
- **Buffered probes are identified.** If no token streams, OMP reports a decode rate of 0 and TTFT
  equal to the full response time. TTFT and whole-request TPS remain usable, Decode TPS does not,
  and the end-to-end projection uses whole-request TPS.
- **Inflated decode rates are identified.** Some endpoints hide reasoning until visible text
  starts. Because `generationTps / tokensPerSecond` equals request time over decode time, a decode
  rate at least twice TPS means the first token arrived after the first half of the request. Such
  probes are flagged `inflated`, excluded from Decode TPS, and projected with whole-request TPS.
- **Failures stay isolated.** A failed probe does not discard other probes for that model. Each
  probe has a 960 s outer limit: OMP's stream watchdog allows 900 s without a first or next event,
  plus 60 s for startup. A timeout is counted as stalled. After two consecutive stalls, remaining
  probes for that model are skipped.
- **Reports are checked.** A bench report that names another model or contains extra results is
  rejected rather than attributed to the wrong model.
- **Notes retain caveats.** Rows below the selected valid count, and buffered or inflated rows,
  receive notes with cause counts and the first error. Ctrl-C still prints completed rows and
  their notes, then exits 130.

## Disclosed versus served

The second table has one row per completed model. Disclosed values come directly from
`omp models --json`:

- **Disclosed name**, **Ctx**, and **Max tokens** are `name`, `contextWindow`, and `maxTokens`.
- **Thinking** is the catalog's supported effort ladder, not necessarily the default or the value
  sent on a request.
- **Input** lists the disclosed input kinds, such as text or image.

Served values come from this run's probes:

- **Endpoint** is reduced to URL scheme, host and optional port, and path. User information, query
  strings, and fragments are removed.
- **Wire model** is the `body.model` sent in the captured request. **Reported model** is the
  `model` string in the response stream. These can differ from the OMP selector.
- **System fingerprint** is the response's `system_fingerprint` when present.
- **Wire effort** is `body.reasoning_effort` or `body.reasoning.effort`, depending on request
  style. `not sent` means a parsed request contained neither field.
- **Reasoning tokens** is yes when a response reports a positive `reasoning_tokens` count, no for
  an explicit zero, and `—` when the response does not report it.
- **Output tokens (median)** is the median output-token count among captured probes.

A row is flagged when a reported model differs from its requested wire model, or when probes
disagree on endpoint, wire model, reported model, fingerprint, effort, or reasoning-token
presence. The notes name the differing fields. `varies` marks a field with conflicting values.
Output-token counts are expected to vary and therefore do not trigger a disagreement flag.

### What is captured, and what is never stored

With served capture enabled (the default), each probe runs with `PI_REQ_DEBUG=1` in its child
process environment. OMP 19.6.0 then writes `rr-session-<n>.json` and
`rr-session-<n>.res.log` in that process's working directory.

For every probe, `omp-tps` creates a fresh private directory with mode 0700 using
`tempfile.mkdtemp` (and therefore honoring `TMPDIR`). It reads only the allow-listed fields above,
then deletes the directory in a `finally` path on success, subprocess failure, timeout, and
Ctrl-C. Request and response bodies, prompts, headers, authorization values, cookies, and
key-like fields are never printed, logged, added to the report, or retained in result files. A
capture containing such fields is still parsed only for the allow-listed fields before deletion.

If capture files are missing or unparsable, affected served cells show `—`, a note says capture
was unavailable, and throughput results remain unchanged. Use `--no-served` to disable both the
capture and the second table; no capture directory or debug environment variable is then created.

### Why capture is on by default

On this host with OMP 19.6.0, the same model was run six times, alternating capture on and off,
with one probe per run (three runs in each mode). The observed values were:

| Mode | TTFT values (s) | TTFT median (s) | TPS values | TPS median |
|---|---|---:|---|---:|
| Capture on | 1.44, 1.11, 1.08 | 1.11 | 80.69, 105.91, 102.55 | 102.55 |
| Capture off | 1.08, 1.61, 1.34 | 1.34 | 88.60, 93.82, 87.93 | 88.60 |

The median shifts were 0.23 s lower TTFT and 13.95 TPS higher throughput with capture. Both were
smaller than the overall probe-to-probe spread across the six runs: 0.53 s for TTFT and 25.22 TPS.
This small local measurement found no capture overhead distinguishable from normal variation, so
capture remains enabled by default. It is not a guarantee about other OMP versions or hosts.

## Scope and effort rules

Without explicit selectors, the scope comes from OMP's `enabledModels` setting. Entries can be:

- `provider/model`, which never selects a same-named model from another provider;
- a bare model id, if it is unique across providers;
- a role (`@role` or `pi/role`), resolved through `modelRoles`;
- a slash-aware glob (`*`, `?`, `[...]`, `**`), selecting every match.

Ambiguous bare ids are skipped rather than charged on several providers. stderr identifies skipped
entries and summarizes the counts. An empty `enabledModels` selects the whole chat catalog and
says so on stderr. Explicit command-line selectors must be exact catalog keys after removing a
recognized effort suffix; an unknown selector is an error before any probe is sent.

Rows whose id or name contains `embed` or `rerank` are excluded because OMP can list some such
models as chat. An unknown context window does not exclude a model.

Reasoning effort is resolved as follows:

- `:off`, `:none`, `:minimal`, `:low`, `:medium`, `:high`, `:xhigh`, `:max`, or `:persistent` is
  sent as specified, except `none` is sent as `off`;
- `:auto` or `:inherit` sends the bare selector, matching `omp bench` behavior, so no effort is
  sent and the endpoint default applies;
- otherwise the tool chooses `high`, because `omp models --json` discloses a supported ladder but
  not a per-model default; the notes identify this fallback;
- models without effort control show `none`.

A literal catalog model name ending in something like `:free` or `:max` takes precedence over an
effort suffix.

## Run time

Models and probes run sequentially. An ordinary probe takes as long as the endpoint needs. For
`P` probes per model:

- a model that only stalls costs `min(P, 2) × 960 s`, after which its remaining probes are skipped;
- the ceiling is `P × 960 s` when stalls alternate with answers that each take nearly the full limit.

The default ceiling is therefore 80 minutes per model; `--quick` has a 32-minute ceiling and
`--probes 1` a 16-minute ceiling. For `N` models, multiply by `N`. These are timeout ceilings, not
expected response times.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Every measured row has all selected probes valid (buffered and inflated probes still count), or a dry run completed. |
| 1 | At least one measured row has fewer valid probes than selected. |
| 2 | Usage error or nothing to do: invalid probe count, incompatible options, unknown selector, no matching chat model, or a catalog/settings/version call failure. No probes are sent. |
| 130 | Interrupted with Ctrl-C. Completed rows and notes are still printed. |

## JSON output

`--json` writes one JSON document to stdout; progress and errors still go to stderr. The document
has `schemaVersion` (currently 1), `run`, `models`, and top-level `notes`.

- `run` contains `timestamp`, `ompVersion`, `probes`, and `maxTokens`.
- Each `models` entry contains `selector`, the raw disclosed fields, resolved `effort`, `valid`,
  display `status`, numeric `medians`, aggregate `served`, per-probe `samples`, and row `notes`.
- Each probe sample has a 1-based `probe` number, a `status` (`valid`, `buffered`, `inflated`,
  `failed`, `stalled`, `invalid`, `not_run`, or `missing`), nullable metrics, `outputTokens`,
  `error`, `problem`, and its allow-listed `served` capture.
- Aggregate served data includes mismatch/disagreement booleans and capture availability. With
  `--no-served`, aggregate and per-probe `served` values are null.
- Median end-to-end projections and per-probe projections are keyed by output length, currently
  `800` and `2000`. JSON numbers are not rounded to the two decimals used by Markdown.

Example shape, with values abbreviated:

```json
{
  "schemaVersion": 1,
  "run": {"timestamp": "2026-12-15 00:02:14 UTC", "ompVersion": "omp/19.6.0", "probes": 1, "maxTokens": 2048},
  "models": [
    {
      "selector": "provider/model",
      "disclosed": {"name": "Example", "contextWindow": 200000, "maxTokens": 8192, "thinking": ["low", "high"], "input": ["text"]},
      "effort": "high",
      "valid": 1,
      "status": "1/1",
      "medians": {"ttftSeconds": 1.0, "tps": 50.0, "decodeTps": 55.0, "e2eSeconds": {"800": 15.5, "2000": 37.4}},
      "served": null,
      "samples": [
        {
          "probe": 1,
          "status": "valid",
          "ttftSeconds": 1.0,
          "tps": 50.0,
          "decodeTps": 55.0,
          "e2eSeconds": {"800": 15.5, "2000": 37.4},
          "outputTokens": 800,
          "error": null,
          "problem": null,
          "served": null
        }
      ],
      "notes": []
    }
  ],
  "notes": []
}
```

## Development

```sh
python3 -m unittest discover -s tests
ruff check
```

The tests are offline: they mock OMP subprocesses and never send inference requests. They cover
catalog selection, metric validation, served-capture parsing, private-directory cleanup, Markdown
and JSON rendering, and CLI arithmetic and exit codes.

## License

MIT. See [LICENSE](LICENSE).
