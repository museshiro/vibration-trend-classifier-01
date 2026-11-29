[![Vibration Trend Classification and Onset Estimation](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/museshiro/vibration-trend-classifier-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/museshiro/vibration-trend-classifier-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classifier

A Python 3.13 (stdlib only) classifier for vibration sensor time series. Given timestamps and values, it labels the trend as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimates the change onset time when a confirmed change exists.

Method: inactive (floor) readings are split off by the largest multiplicative gap; rules A/B decide `insufficient_data` early; baseline noise is estimated from block medians of the first third (with an outlier-cluster trim, so restart transients do not inflate it); a two-pass jump scan (windows 12 and 5) with a within-group z-test finds candidate changes; an episode ends only when the level falls back below the half-height to the peak so far and stays there; persistent changes are split into rise vs step by comparing thirds of the post-change segment, and sharp onsets are refined to the largest 4-vs-4 reading jump.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `*.in` file (one JSON line: `{"timestamps": [...], "values": [...]}`) and writes the matching `*.out` file with one JSON line: `{"label": ..., "onset_time": ...}`. Any unreadable or malformed case degrades to `{"label": "insufficient_data", "onset_time": null}` instead of crashing.

## License

MIT

## Tests

Validated against all 8 dev examples with the official checker: **8/8 PASS**, deterministic (two runs byte-identical), max ~58 ms per case (limit 1.2 s), 147 ms for a 30,000-reading case. A 14-case synthetic suite (rules A/B/C, gap steps, transients, sparse spikes, slow/two-stage rises, cycles, operating levels, n=30000) also passes 14/14.
