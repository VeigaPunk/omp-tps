# omp-tps

`omp-tps` measures how fast the chat models you use through OMP (the `omp` coding-agent CLI)
answer: time to first token, throughput, and how long a response of a given length would take
end to end. It sends five probes per model through `omp bench` and prints one Markdown table
row per model, followed by notes on every row that is not fully trustworthy.

> **Cost warning.** A live run sends real requests to your providers and consumes their quota:
> five requests per model, each asking for about 600 words with a 2048-token output cap.
> `omp-tps --dry-run` sends no inference request and costs nothing; run it first to see what a
> live run would probe.

## Requirements

- Python 3.10 or newer. No third-party packages.
- The `omp` CLI on `PATH`, configured with the providers you want to measure. `omp-tps` only
  calls `omp models --json`, `omp config get enabledModels --json`, `omp config get modelRoles
  --json` (only when the scope uses roles) and `omp bench ... --json`.

## Install

```sh
uv tool install /path/to/omp-tps             # or: uv tool install --editable /path/to/omp-tps
omp-tps --help
```

## Usage

```sh
omp-tps --dry-run                  # preview the models in enabledModels; no inference
omp-tps                            # measure that scope (the whole chat catalog if it is empty)
omp-tps --all                      # measure every available OMP chat model
omp-tps provider/id                # measure exact selectors instead of the scope
omp-tps provider/id:low other/id   # a selector can carry an :effort suffix
omp-tps > results.md               # the table goes to stdout, progress to stderr
```

`--all` and explicit selectors cannot be combined. Press Ctrl-C to stop a live run: the rows
already finished and their notes are still printed, and the exit code is 130.

`--dry-run` prints one tab-separated line per planned model: selector, context window, the
reasoning effort that would be sent, and where that effort comes from. stderr shows how many
requests a live run would send.

## What it measures

Each model gets five sequential probes. Every probe is its own `omp bench` call
(`--runs 1 --par 1 --profile chat --max-tokens 2048 --service-tier none`) with the same prompt,
which asks for about 600 words of plain prose on B-tree insertion. Every probe opens a fresh
connection, so each TTFT includes connection setup.

Every value comes from `omp bench --json`, one value per probe. Each column is the **median over
the valid probes** counted in the OK column:

| Column | Meaning |
|---|---|
| Ctx | The model's context window from `omp models --json` (`contextWindow`); `—` when unknown. |
| Reasoning | The effort sent (see [Scope](#scope)); OMP may clamp it to the model's supported ladder, and the column shows the effort OMP reports. |
| TTFT (s) | Request start to the first streamed token. For a buffered response nothing streams, so OMP reports the whole response time here. |
| TPS | OMP's `tokensPerSecond`: output tokens over the whole request time. Every valid probe has it, buffered or not. Output counts can include hidden reasoning tokens. |
| Decode TPS | OMP's `generationTps`: output tokens over the time after the first token. Taken only from probes that streamed and whose first token arrived in the first half of the request. |
| E2E 800 / 2000 toks (s, est.) | A projection, not a separate request: `TTFT + N / decode TPS` for a trusted streamed probe, `N / TPS` for a buffered or inflated one. The cell is the median of the per-probe projections. |
| OK | Valid probes out of 5, plus `buffered` and/or `inflated` when any probe was. |

### Why the numbers can be trusted

- **Valid probes only.** A probe counts when it succeeded with a positive TTFT, duration and TPS
  and a non-negative decode rate, all finite numbers. OMP writes TTFT 0 when it could not measure
  it; such probes are counted as invalid, never averaged in.
- **Buffered probes.** A provider that returns the whole answer at once streams nothing: OMP
  reports a decode rate of 0 and TTFT equal to the whole response time. These probes keep their
  TTFT and TPS, are left out of Decode TPS, and their projection uses whole-request TPS.
- **Inflated probes.** Some providers hide reasoning until the visible text starts, so the first
  token arrives late and the decode window is short. Since `generationTps / tokensPerSecond`
  equals request time over decode time, a decode rate at least 2× TPS means the first token came
  after the first half of the request. Those probes are flagged `inflated`, left out of Decode
  TPS, and projected with whole-request TPS.
- **Stalled probes.** Each probe has a 960 s limit: OMP's stream watchdog gives up after 900 s
  without a first or next event, plus a minute for start-up. A probe that hits the limit is
  abandoned and counted as stalled; it costs only itself, and the row keeps the other probes.
  After 2 consecutive stalls the model's remaining probes are not run.
- **Notes.** Every row below 5/5, or with buffered or inflated probes, gets a note with the
  count of each cause (failed, stalled, not run, buffered, inflated, invalid, missing) and the
  first error. A bench report that names a different model or holds extra results fails the
  whole row rather than being attributed to the wrong model.

## Scope

Without arguments, `omp-tps` measures the models in OMP's `enabledModels` setting. Entries can be:

- `provider/model`: matches only that provider's model, never a same-named model elsewhere;
- a bare model id, when it is unique across providers;
- a role (`@role` or `pi/role`), resolved through `modelRoles`;
- a slash-aware glob (`*`, `?`, `[...]`, `**`), which selects every model it matches.

Ambiguous names are skipped rather than charged on several providers. stderr lists each skipped
entry as not in the catalog or ambiguous, then a count. An empty `enabledModels` means the
whole chat catalog, and stderr says so.

Explicit selectors on the command line must be exact `provider/model` keys from the catalog;
an unknown one is an error and nothing is sent.

Chat rows whose id or name says `embed` or `rerank` are skipped (OMP lists some embedding models
as chat). Models with an unknown context window stay selectable.

Reasoning effort per model:

- a `:effort` suffix in scope or on the command line (`off`, `none`, `minimal`, `low`, `medium`,
  `high`, `xhigh`, `max`, `persistent`) is sent as given (`none` is sent as `off`);
- `:auto` or `:inherit` sends the bare selector, as `omp bench` itself does for both suffixes,
  so the provider's default applies;
- otherwise `high`, this tool's own default, because `omp models --json` lists only the supported
  effort ladder, never a per-model default. The table output says so when it applies;
- models without effort control show `none`.

A literal model name that ends in something like `:free` or `:max` takes precedence over the
effort suffix.

## Run time

Probes run one after another. A probe that answers normally takes as long as the provider
needs. Worst cases per model:

- a model that only stalls: 2 × 960 s = 32 minutes, then its remaining probes are skipped;
- the ceiling, stalls alternating with answers that each take almost the full limit:
  5 × 960 s = 80 minutes.

A live run over N models can therefore take up to N × 80 minutes in the worst case.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Every measured row has 5/5 valid probes (buffered or inflated probes still count as valid), or a dry run finished. |
| 1 | At least one row has fewer than 5 valid probes. |
| 2 | Usage error or nothing to do: bad arguments, `--all` combined with selectors, an unknown selector, no matching chat models, or an `omp` call that failed while reading the catalog or settings. No probes are sent. |
| 130 | Interrupted with Ctrl-C. |

## Development

```sh
python3 -m unittest discover -s tests
```

The tests are offline: they never start an `omp` process or send a request.
