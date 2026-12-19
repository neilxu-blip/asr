# Host identification

The identity runner keeps Host A, Host B and Host C as candidates for every anonymous cluster. A two-speaker count controls diarization only. Matching is independent per cluster, so several clusters may suggest the same host and another host may be absent. Weak similarity, a small top-two margin, inconsistent passage matches, missing enrollment, and missing frozen policies produce UNKNOWN.

The current repository contains an evaluation MP3 and an example enrollment manifest. Labeled enrollment, development audio, and independently verified absent-host or unknown-speaker annotations are pending. The real smoke run extracted ten shared six-second passages, five per existing Python speaker cluster. WeSpeaker produced ten 256-dimensional embeddings, and ReDimNet2 produced ten 192-dimensional embeddings. Named matching, native LocalScribe enrollment and the absent-host test remain pending. Current UNKNOWN output records missing enrollment rather than a successful rejection test.

## Prepare and compare

Fill `enrollment/manifest.local.toml` using the existing [manifest example](enrollment/manifest.example.toml). Include all three hosts and preserve each sample's source recording. Use different source recordings for enrollment, development and held-out evaluation. The audio ledger rejects enrollment from an already evaluated recording. Passages should contain one clean voice and be checked by listening.

```sh
uv run --locked python -m volley_bench.identification prepare \
  --suite results/options-180-780 \
  --output results/identity-enrolled \
  --enrollment enrollment/manifest.local.toml
uv run --locked python -m volley_bench.identification run results/identity-enrolled/dataset.json
```

The suite supplies the existing baseline anonymous timeline, native transcript and fixed Qwen words. The first two identity encoders use exactly the same clusters and WAV passages. Selection removes overlapping speech, adds a 250 ms boundary guard, and selects up to five disjoint six-second passages per cluster. It favors different clean regions before adding more windows from a long region. The selection is a machine estimate of clean speech. Enrollment uses the same mono 16 kHz PCM preprocessing and six-second windows. Clean enrollment fragments of two to six seconds are repeated to fill the window, with their real duration recorded. Repetition adds no evidence. Shorter fragments are skipped. Identical enrollment waveforms cannot be labeled as different hosts.

WeSpeaker uses `pyannote/wespeaker-voxceleb-resnet34-LM` through the installed Python `Model`/whole-window `Inference` API on CPU for both enrollment and evaluation. Speech-Swift uses its verified `speech embed-speaker FILE --engine redimnet2 --json` command for both. Its ReDimNet2 CoreML backend uses the tool's default allowed compute units, `.all`. Model revisions, weight metadata, dependency/backend fingerprints, exact commands, errors and raw embedding outputs are retained under the ignored result directory. [WeSpeaker API](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) · [ReDimNet2 interface and model contract](https://huggingface.co/aufklarer/ReDimNet2-B6-CoreML)

Vectors are normalized and averaged into a separate prototype for each host within each model. A cluster score is the mean cosine similarity of its selected passages to that model's host prototype. The runner retains all three scores and the runner-up. It checks that the per-passage best host agrees before suggesting a name. Embeddings and thresholds are never transferred between models or backends. Scores are similarities, and the runner does not convert them into probabilities.

Successful banks resume on rerun after checking dataset and passage hashes. Use a new output directory for another extraction trial. `review.md` and `review.csv` contain timestamp, anonymous speaker ID, machine suggestion, runner-up, cosine score, UNKNOWN reason, and listening links. `MODEL-named.txt` and JSON retain anonymous IDs and explicitly label machine suggestions. `native-python.json` preserves the baseline's original anonymous end-to-end output separately.

## Development and frozen thresholds

Without development data, scores can be inspected but automatic naming stays UNKNOWN. To calibrate, prepare separate actual development suites with `--role development` and the same enrollment manifest, then extract both models. Create a local cases file that points to those datasets and model banks. Its `cases` array contains objects with `dataset`, `embeddings` and a `labels` mapping from anonymous cluster IDs to Host A, Host B, Host C or UNKNOWN. Those labels must come from independent listening. Each case is specific to one identity model.

```sh
uv run --locked python -m volley_bench.identification freeze \
  annotations/wespeaker-development-cases.json enrollment/wespeaker-frozen.json
uv run --locked python -m volley_bench.identification freeze \
  annotations/redimnet2-development-cases.json enrollment/redimnet2-frozen.json
uv run --locked python -m volley_bench.identification review \
  results/identity-enrolled/dataset.json \
  --wespeaker-policy enrollment/wespeaker-frozen.json \
  --redimnet2-policy enrollment/redimnet2-frozen.json
```

Calibration requires labeled development examples covering all three hosts and an unknown voice. Insufficient coverage is reported, leaving naming withheld. The search chooses score and margin cutoffs that accept the most correct development names while accepting no incorrect development names, with conservative tie-breaking. At least two evaluation passages and consistent passage winners are required. A policy records model/backend, enrollment fingerprint, development source hashes and label counts, and refuses overwrite. Evaluation rejects a policy trained on its source recording or created with another encoder, preprocessing, backend or enrollment bank. Small development sets can overfit, and their limitations are recorded in the policy. No held-out audio or absence labels enter threshold selection.

To record a name you have verified, supply `--verified annotations/verified-identities.json` to `review`. That file contains `dataset_sha256` from the review and `hosts`, a mapping from anonymous cluster ID to your verified Host A/B/C label. Verification remains separate from the original machine suggestion. Words with ambiguous anonymous attribution remain UNKNOWN even when a cluster identity is verified.

## Native LocalScribe and TypeWhisper

```sh
uv run --locked python -m volley_bench.identification native-local \
  results/identity-enrolled/dataset.json --speakers 2
uv run --locked python -m volley_bench.identification review results/identity-enrolled/dataset.json
```

LocalScribe runs in an isolated copy of its source using its installed environment and models. Its native enrollment CLI receives all three hosts, and its native English Whisper plus sherpa-onnx pipeline receives the evaluation audio and speaker count. The original checkout's profiles are preserved. Native commands and original Markdown are retained under `native-local/`; a separate CSV, JSON and readable transcript label names as unverified native machine suggestions. Scores and runner-up margins are N/A because the native CLI does not export them. The strict review keeps UNKNOWN where native ambiguity cannot be assessed, alongside the raw native name.

The inspected LocalScribe implementation uses anchored clustering with `max(requested_speakers, enrolled_profiles)` and suppresses repeated assigned names. Thus three enrolled profiles create at least three anchored clusters even when `--speakers 2` is passed. Its native threshold is the upstream 0.5 default and remains explicitly uncalibrated here. This native behavior is retained for inspection and remains separate from the fixed-cluster encoder comparison. Its own native filtering/enrollment behavior is preserved. [Native LocalScribe implementation](https://github.com/omansour/localscribe)

The installed Speech-Swift embedding command has no native named end-to-end transcript. Its controlled identity wrapper is exported alongside the original anonymous Python transcript.

TypeWhisper remains manual/not tested. Check the installed app release and Premium entitlement first. In a separate enrollment recording, name each verified speaker and explicitly save that voice profile. Keep all three profiles saved for evaluation. Do not confirm suggestions or teach profiles from held-out audio before recording results. Enrollment/confirmation in the documented 1.8 API requires Premium, available local voice data, and at least 20 seconds of speech. Preserve native History export with `suggested_name`, `name`, `voice_state`, `profile_id`, and timestamps. Name-only edits and saved-profile enrollment are distinct operations. Stop if a purchase is required. [Saved-profile API and eligibility](https://github.com/TypeWhisper/typewhisper-mac#name-speakers-and-teach-voice-profiles)

## Held-out audits

The matcher never receives an absent-host label. After inference, supply independent human annotations to the audit command. The annotation JSON must contain the dataset hash, `human_verified: true`, the actual `absent_host`, and optional `unknown_intervals` containing source-second `start`, `end`, `kind`, and `human_verified: true`. Use an ad, guest or interview only if its speaker and interval have actually been checked.

```sh
uv run --locked python -m volley_bench.identification audit \
  results/identity-enrolled/review.json annotations/held-out-identity-labels.json \
  results/identity-enrolled/held-out-audit.json
```

The audit reports every interval and union duration assigned to the absent host. It also lists enrolled-name assignments inside verified unknown-speaker intervals. Native LocalScribe raw suggestions are audited separately when a native result exists. Missing enrollment yields a pending result instead of a zero-error claim. Missing frozen thresholds are flagged as a limited test with names withheld. Today's `test-status.json` records the pending data and tests explicitly.
