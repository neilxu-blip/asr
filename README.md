# Volley Talk ASR benchmark

For the ten-minute multi-tool speaker comparison, see [the comparison runner and TypeWhisper manual procedure](COMPARISON.md).

For host enrollment, UNKNOWN handling, identity-model comparison and held-out audits, see [speaker identification](IDENTIFICATION.md).

Run English Qwen3-ASR 1.7B on Apple Silicon with `mlx-qwen3-asr`, word timestamps from Qwen3-ForcedAligner, and the package’s pyannote Community-1 diarization helpers. MLX uses Metal. Diarization defaults to Apple GPU neural inference through MPS. Use `--diarization-device cpu` for CPU diarization. Community-1 also performs preprocessing and clustering on CPU. Model weights come from Hugging Face and all audio processing happens locally.

## Setup

Run from this repository on your Apple Silicon Mac. If needed, install `uv` and `ffmpeg` with `brew install uv ffmpeg`.

```sh
uv python install 3.12
uv sync --locked
uv run --locked python -m volley_bench doctor
```

The project pins [mlx-qwen3-asr 0.4.4](https://pypi.org/project/mlx-qwen3-asr/0.4.4/) with its `diarize` extra. For upstream diagnostics, run `uv run --locked mlx-qwen3-asr --help` or `uv run --locked mlx-qwen3-asr --doctor`. The wrapper uses the upstream `transcribe` API and native aligner, then the same speaker-turn inference and word-attribution helpers with an explicitly placed Community-1 pipeline. A failed MPS pipeline raises an error. See the [upstream installation and API reference](https://github.com/moona3k/mlx-qwen3-asr#installation).

The setup Mac was an Apple M5 MacBook Pro with 32 GB of memory and macOS 27.3. Verified there were Python 3.12.15, uv 0.13.5, FFmpeg/FFprobe 9.0.2, mlx-qwen3-asr 0.4.4, MLX/MLX Metal 0.32.5, pyannote.audio 4.2.0, torch 2.15.0, torchaudio 2.11.1, torchcodec 1.0.0, and huggingface-hub 1.33.0. Each run records the active versions and model revisions. Run `doctor` in a local terminal with Metal access if your execution environment restricts GPU access.

## Community-1 access and first download

1. Sign in to Hugging Face and accept the terms on the [Community-1 model page](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a **Read** token in the same account at [Hugging Face token settings](https://huggingface.co/settings/tokens). In your terminal, run `uv run --locked hf auth login --format human`, choose **Paste an access token**, and enter it at the hidden prompt. The login saves the token in Hugging Face’s user cache. You can check the active account with `uv run --locked hf auth whoami`.
3. Fetch the pinned weights separately from inference. Allow about 7 GB for model weights on disk.

```sh
uv run --locked python -m volley_bench models
```

The default model cache is `.cache/hub/` in this repository. `models` prints per-model acquisition times and indicates which snapshots were cached. Once the weights are present, use `--offline` on `run` to require a cache hit. The public ASR and aligner are also available independently through `models --asr-only` and `run --asr-only`.

## Benchmark an episode

```sh
episode='data/Volley Talk with Sarah Pavan - #1 Pitt Falls to SMU, Beason Needs to Play 6 Rotations for Nebraska.mp3'
uv run --locked python -m volley_bench run "$episode"
```

This runs the full episode with GPU diarization and automatic speaker counting. To run the 3:00–3:30 excerpt or explicitly choose CPU diarization, use the corresponding command below.

```sh
uv run --locked python -m volley_bench run "$episode" --start 180 --end 210
uv run --locked python -m volley_bench run "$episode" --diarization-device cpu
```

Speaker count is automatic by default with the upstream range of one to eight. Add `--num-speakers 2` or `--num-speakers 3` for an excerpt or episode with a known count. `--start` and `--end` accept seconds or `HH:MM:SS.sss` and refer to the source timeline. For a new file, use `episodes/example.mp3` in place of `"$episode"`.

`prepare` accepts the same path and time options. It reports the path to the shared input WAV without loading the models. The first preparation decodes the full MP3 to mono 16 kHz signed 16-bit PCM under `results/inputs/`. Excerpts are cut from that PCM and cached by source content and sample range. Original files, silence, and playback speed are preserved. The same waveform goes to both the recognizer and diarizer.

Each run writes `transcript.txt` and `transcript.json` under `results/runs/`. Timestamps in both files are in original episode time, including for excerpts. JSON includes anonymous `speaker_id` values, word alignment, the full transcript, audio duration, and settings. Speaker IDs are local to a run. The package uses Community-1’s exclusive diarization to assign a single speaker to a transcript span. Use `annotations/` for any human labels you want to keep separately.

`timing.elapsed_seconds` covers preparation through inference. `processing_seconds` includes importing and loading the models, transcription, alignment, and diarization. The real-time factor divides processing seconds by audio seconds. The JSON reports model acquisition separately, with per-model cache status and timing. The `audio` fields report the original decode and any excerpt extraction separately.

New runs also record `asr_seconds`, `alignment_seconds`, and `diarization_seconds`. These include startup and model loading. Alignment measures the cumulative time inside native alignment calls, including lazy model loading. ASR timing includes input loading and pipeline overhead and excludes those alignment calls. Diarization includes imports, model loading, device transfer and speaker attribution. MLX and MPS are synchronized at timing boundaries. The JSON records the actual diarization pipeline device. Existing exports retain their original timing fields.

To repeat the CPU/GPU comparison, run each command sequentially on the same excerpt. The environment setting disables PyTorch operator fallback for the GPU measurement.

```sh
uv run --locked python -m volley_bench run "$episode" --start 180 --end 210 --offline --diarization-device cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 uv run --locked python -m volley_bench run "$episode" --start 180 --end 210 --offline
```

On the M5, three sequential trials per device on the cached 180–210 second excerpt gave the following medians. Each trial started a fresh process. The raw runs and verification results are recorded in `results/comparisons/cpu-mps-180-210.json`.

| Stage | CPU diarization run | MPS diarization run |
| --- | --- | --- |
| ASR | 4.31 s | 4.08 s |
| Alignment | 0.55 s | 0.46 s |
| Diarization | 12.14 s | 4.05 s |
| Total processing | 17.42 s | 8.57 s |

All six runs detected two anonymous speakers and produced 87 identical timed words with identical word-level speaker assignments. The TXT and JSON exports passed consistency checks within source seconds 180–210. CPU runs emitted the previously observed pooling warning. GPU runs completed with PyTorch operator fallback disabled. These measurements cover the 30-second excerpt.

The 180–210 second smoke test on the M5 produced 87 timestamped words in 7.55 seconds of local ASR processing, with TXT and JSON exports. The initial parallel downloads took about 300 seconds for Qwen3-ASR and 269 seconds for the aligner. The first smoke test used `--asr-only --offline`.

The authenticated diarized smoke test reused that cached excerpt and automatically detected `SPEAKER_00` and `SPEAKER_01`. It produced six transcript spans and 87 timed words in 21.45 seconds of processing. Community-1 acquisition took 4.11 seconds separately. The exports in `results/runs/20261217T050054Z-8813ca45/` passed checks for identical TXT/JSON speaker IDs, text and timestamps, chronological spans, and bounds within source seconds 180–210. Pyannote emitted a pooling standard-deviation warning and the run completed successfully. Speaker attribution accuracy remains unscored against human annotations.

## Prepare host enrollment clips

Copy the [example manifest](enrollment/manifest.example.toml) to `enrollment/manifest.local.toml`, then fill in at least one clean sample each for Host A, Host B, and Host C. Existing clips use `clip` and `source_episode` to preserve provenance. Use `standalone = true` only for a dedicated recording with no parent episode. Episode samples use `episode`, `start`, and `end`. Paths are relative to the manifest.

```sh
uv run --locked python -m volley_bench enroll enrollment/manifest.local.toml
```

The enrollment command writes PCM clips and a provenance file under `enrollment/prepared/`. The baseline assigns anonymous speakers independently of those samples. Choose different source recordings for enrollment and evaluation. Both commands check an ignored ledger in `data/.benchmark-sources.json` and reject shared source recordings and byte-identical copies, even when the requested intervals differ. Keep provenance for edited or re-encoded copies since a content hash changes when the file is re-encoded.
