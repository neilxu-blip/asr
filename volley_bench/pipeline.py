from dataclasses import replace
import sys
from time import perf_counter


def transcribe_stages(audio_path: str, paths: dict, *, device: str,
                      num_speakers: int | None, asr_only: bool):
    """Time the upstream recognizer, aligner and Community-1 integration separately."""
    from .models import ALIGNER, ASR, DIARIZATION

    asr_started = perf_counter()
    import mlx.core as mx
    from mlx_qwen3_asr import transcribe
    from mlx_qwen3_asr.forced_aligner import ForcedAligner
    from mlx_qwen3_asr.audio import load_audio_np

    alignment_seconds = 0.0

    class TimedAligner(ForcedAligner):
        def align(self, audio, text, language):
            nonlocal alignment_seconds
            mx.synchronize()
            started = perf_counter()
            try:
                return super().align(audio, text, language)
            finally:
                mx.synchronize()
                alignment_seconds += perf_counter() - started

    waveform = load_audio_np(audio_path)
    aligner = TimedAligner(paths[ALIGNER])
    print("Running ASR and alignment", file=sys.stderr, flush=True)
    result = transcribe(
        waveform, model=paths[ASR], forced_aligner=aligner, language="English",
        return_timestamps=True, return_chunks=asr_only,
    )
    mx.synchronize()
    timings = {
        "asr_seconds": perf_counter() - asr_started - alignment_seconds,
        "alignment_seconds": alignment_seconds,
        "diarization_seconds": 0.0,
    }
    print(f"ASR {timings['asr_seconds']:.3f}s, alignment {alignment_seconds:.3f}s",
          file=sys.stderr, flush=True)
    if asr_only:
        return result, timings, None

    diarization_started = perf_counter()
    import torch
    from pyannote.audio import Pipeline
    from mlx_qwen3_asr.diarization import (
        DiarizationConfig, infer_speaker_turns, diarize_word_segments,
        build_speaker_segments_from_turns,
    )

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS GPU is unavailable in this process.")
    print(f"Running Community-1 on {device}", file=sys.stderr, flush=True)
    pipeline = Pipeline.from_pretrained(paths[DIARIZATION])
    if pipeline is None:
        raise RuntimeError("Community-1 failed to load.")
    pipeline.to(torch.device(device))
    actual_device = str(pipeline.device)
    if actual_device != device:
        raise RuntimeError(f"Requested diarization on {device}, got {actual_device}.")
    # An explicit pipeline prevents upstream retrying the entire run on CPU.
    turns = infer_speaker_turns(
        waveform, sr=16_000, config=DiarizationConfig(num_speakers=num_speakers, device=device),
        _pipeline=pipeline,
    )
    words = diarize_word_segments(result.segments or [], speaker_turns=turns)
    spans = build_speaker_segments_from_turns(
        speaker_turns=turns, word_segments=words, language=result.language,
    )
    if device == "mps":
        torch.mps.synchronize()
    timings["diarization_seconds"] = perf_counter() - diarization_started
    print(f"Diarization {timings['diarization_seconds']:.3f}s on {actual_device}",
          file=sys.stderr, flush=True)
    return replace(result, segments=words, speaker_segments=spans), timings, actual_device
