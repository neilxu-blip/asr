# Speaker comparison

The first comparison uses source seconds 180–780, a ten-minute excerpt from the known two-host episode. The previous full transcript shows sustained turns and short exchanges there. Those model outputs guided selection. Human interruption and overlap labels are still needed for accuracy evaluation.

```sh
uv run --locked python -m volley_bench.compare prepare 'data/Volley Talk with Sarah Pavan - #1 Pitt Falls to SMU, Beason Needs to Play 6 Rotations for Nebraska.mp3'
uv run --locked python -m volley_bench.compare run
uv run --locked python -m volley_bench.compare report
```

Runs resume completed commands from `results/options-180-780/raw/`. Every invocation retains its exact argument list, working directory, environment overrides, UTC start, wall time, exit status, stdout, and stderr. Failed invocations remain beside subsequent attempts. Audio and transcripts stay ignored by Git. The report uses the latest matching attempt. To perform a new timing trial, move the existing suite to a new name under `results/` before running again.

`review.md` contains the compact run tables and matching review windows. `review-A.csv` covers every fixed Qwen word. `normalized.json` retains all timelines and ambiguity flags. Comparison A uses the same union-overlap rule for every independent timeline. Comparison B retains native speaker-attributed text. Text from another ASR engine is never scored as a speaker error. IDs are local to each output. Audio origins remain at episode seconds in the review, while native tool outputs retain their original excerpt-relative times.

The Python baseline shares one actual native Qwen/aligner pass across count modes. Its native exclusive word-attribution helpers produce comparison B, while the regular overlapping pyannote annotation feeds A. Baseline B wall time is explicitly the sum of the two captured stages. Shared ASR work is counted for each mode's total.

## Software and verified interfaces

Speech-Swift is installed through `brew install speech`. The captured bottle metadata identifies the executable release. `speech diarize --help` is captured before execution. All three models start on the documented CoreML CPU+GPU backend. Only Community-1 accepts an exact speaker count in this CLI. The installed transcription command has no combined transcription path using these three diarizers, so their native B entries are N/A. A Qwen-aligned timeline remains part of A. [Speech-Swift documentation](https://github.com/soniqo/speech-swift/blob/main/docs/inference/speaker-diarization.md)

LocalScribe is the Apple Silicon CLI from `omansour/localscribe`. Its isolated source checkout is under `.cache/tools/localscribe/`. Upstream dependencies and the pinned sherpa-onnx wheel source are installed there with Python 3.12. The CLI runs with `--language en --speakers 2`, selecting native Whisper large-v3 and sherpa-onnx. Enrollment storage in that checkout must be empty. A separate call to its native `diarize_and_identify` API obtains the timeline for A. Its original Markdown supplies B. Its internal gain filters preserve time and are recorded as native processing. [LocalScribe installation and CLI](https://github.com/omansour/localscribe)

The logged setup commands install these dependencies and prefetch model weights separately. Source revisions, package versions, upstream READMEs, CLI help and model-download errors live under `raw/` and `provenance/`. All native inference runs are sequential. Initial Speech-Swift calls preserve first-load/download time, followed by a cached call for the table.

## TypeWhisper manual test and import

No TypeWhisper installation or CLI was found in the inspected application locations and PATH. No TypeWhisper result is currently claimed. Upstream 1.8 documents Premium speaker detection and local engines. The locally installed release and entitlement must be checked during this manual test. [Installation and release features](https://www.typewhisper.com/en/docs/mac/installation/)

1. Install the app if you choose, record its About version, and check Premium availability. Stop if speaker detection requires a purchase.
2. Select a local English engine such as WhisperKit large-v3. Turn off text workflows and use anonymous speakers with no voice enrollment.
3. Import the WAV named by `results/options-180-780/input.json`. Run speaker detection with automatic count, then with two speakers if the installed release exposes that setting. Measure each processing wall separately from model downloads. Preserve the original transcript export and settings/version notes.
4. Export a timestamped transcript. For structured speaker JSON, the documented local API accepts `language=en`, `detect_speakers=true`, `response_format=verbose_json` and optional `speaker_count=2` on `/v1/transcribe`. Verify against the installed release first. Use the local API token in your terminal. The native response's `segments` must contain `start`, `end`, `speaker` and `text`. Preserve the original response. [API parameters and speaker export](https://github.com/TypeWhisper/typewhisper-mac#http-api)

Import that actual response with its measured wall time, then regenerate the review.

```sh
uv run --locked python -m volley_bench.compare import-typewhisper /absolute/path/native.json --mode auto --wall-seconds 123.45
uv run --locked python -m volley_bench.compare report
```

Replace `123.45` with the measured wall time. Use `--mode fixed2` for the fixed-count response. This imports B only. If an independent speaker timeline is available, add `--timeline /absolute/path/timeline.json`, an array of `{start, end, speaker}` records in excerpt-relative seconds. Overlaps must stay in that file. ASR transcript spans alone do not establish an independent timeline for A. Unsupported count modes remain N/A. The app's `typewhisper export` command exports settings, so use transcript or API export for this test. [CLI documentation](https://www.typewhisper.com/en/docs/mac/cli/)
