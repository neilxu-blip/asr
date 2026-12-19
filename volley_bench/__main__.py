import argparse
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
from uuid import uuid4

from .audio import RESULTS, enroll, prepare, seconds, write_json
from .models import DIARIZATION, configure_environment, prepare_models


def environment() -> dict:
    packages = {}
    for name in ("mlx-qwen3-asr", "mlx", "mlx-metal", "pyannote-audio", "torch",
                 "torchaudio", "torchcodec", "huggingface-hub"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    tools = {}
    for name, flag in (("uv", "--version"), ("ffmpeg", "-version"), ("ffprobe", "-version")):
        try:
            output = subprocess.check_output([name, flag], text=True)
            tools[name] = output.splitlines()[0]
        except FileNotFoundError:
            tools[name] = None
    return {"python": platform.python_version(), "machine": platform.machine(),
            "macos": platform.mac_ver()[0], "packages": packages, "tools": tools}


def timestamp(value: float) -> str:
    minutes, milliseconds = divmod(round(value * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{milliseconds // 1000:02d}.{milliseconds % 1000:03d}"


def export(result, audio: dict, count: int | None, asr_only: bool, metadata: dict,
           device: str = "mps") -> Path:
    offset = audio["start_seconds"]
    end = offset + audio["duration_seconds"]

    def spans(items: list[dict] | None) -> list[dict]:
        return [{"speaker_id": item.get("speaker"), "text": item["text"],
                 "start": round(min(end, max(offset, offset + float(item["start"]))), 6),
                 "end": round(min(end, max(offset, offset + float(item["end"]))), 6)}
                for item in items or []]

    words = spans(result.segments)
    if asr_only:
        segments = spans(result.chunks)
    else:
        segments = spans(result.speaker_segments)
    speakers = sorted({seg["speaker_id"] for seg in segments if seg["speaker_id"] is not None})
    payload = {
        "schema_version": 1, "timestamp_reference": "source_audio_seconds",
        "audio": audio, "language": result.language, "text": result.text,
        "diarization": None if asr_only else {
            "model": DIARIZATION, "device": device,
            "mode": "automatic" if count is None else "fixed", "requested_count": count,
            "speaker_ids": speakers,
        },
        "segments": segments, "words": words, "finish_reason": result.finish_reason,
        "truncated": result.truncated, **metadata,
    }
    lines = []
    for segment in segments:
        if segment["text"].strip():
            label = f" {segment['speaker_id']}" if segment["speaker_id"] else ""
            text = " ".join(segment["text"].split())
            lines.append(f"[{timestamp(segment['start'])} – {timestamp(segment['end'])}]{label}  {text}")
    if not lines:
        lines.append("No timestamped speech.")
    if result.truncated:
        lines.insert(0, "Warning: transcription hit the upstream token limit.")

    parent = RESULTS / "runs"
    parent.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        folder = Path(staging)
        write_json(folder / "transcript.json", payload)
        (folder / "transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        folder.rename(parent / run_id)
    return parent / run_id


def run(args) -> None:
    started = perf_counter()
    audio = prepare(args.episode, args.start, args.end)
    prepared = perf_counter()
    paths, models = prepare_models(not args.asr_only, args.offline)
    processing_started = perf_counter()
    from .pipeline import transcribe_stages

    print("Transcribing locally", file=sys.stderr, flush=True)
    result, stage_timings, actual_device = transcribe_stages(
        audio["path"], paths, device=args.diarization_device,
        num_speakers=args.num_speakers, asr_only=args.asr_only,
    )
    completed = perf_counter()
    processing_seconds = completed - processing_started
    info = {
        "models": models, "environment": environment(),
        "timing": {"elapsed_seconds": completed - started, "prepare_seconds": prepared - started,
                   "model_acquisition_seconds": processing_started - prepared,
                   "processing_seconds": processing_seconds,
                   **stage_timings,
                   "real_time_factor": processing_seconds / audio["duration_seconds"]},
    }
    output = export(result, audio, args.num_speakers, args.asr_only, info, device=actual_device)
    print(f"{audio['duration_seconds']:.3f}s audio, {processing_seconds:.3f}s processing "
          f"({info['timing']['real_time_factor']:.3f}× real time)")
    print(output)


def positive_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("speaker count must be at least 1")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Local volleyball podcast ASR benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="show tool and package versions and check Metal")
    prep = commands.add_parser("prepare", help="decode and cache the shared evaluation WAV")
    benchmark = commands.add_parser("run", help="transcribe and diarize an episode or excerpt")
    for command in (prep, benchmark):
        command.add_argument("episode", type=Path)
        command.add_argument("--start", type=seconds, default=0.0, help="source offset in seconds or HH:MM:SS")
        command.add_argument("--end", type=seconds, help="end in source time, default end of file")
    benchmark.add_argument("--offline", action="store_true", help="use cached weights only")
    benchmark.add_argument("--diarization-device", choices=("cpu", "mps"), default="mps",
                           help="Community-1 neural inference device, default mps (Apple GPU)")
    modes = benchmark.add_mutually_exclusive_group()
    modes.add_argument("--num-speakers", type=positive_count, help="fixed count, default automatic")
    modes.add_argument("--asr-only", action="store_true", help="diagnostic run without speaker labels")
    samples = commands.add_parser("enroll", help="prepare labeled host clips from a TOML manifest")
    samples.add_argument("manifest", type=Path)
    weights = commands.add_parser("models", help="fetch model weights and report acquisition times")
    weights.add_argument("--asr-only", action="store_true", help="fetch only public Qwen weights")
    args = parser.parse_args()

    try:
        match args.command:
            case "run":
                run(args)
            case "prepare":
                print(json.dumps(prepare(args.episode, args.start, args.end), indent=2))
            case "enroll":
                print(enroll(args.manifest))
            case "models":
                _, metadata = prepare_models(not args.asr_only, offline=False)
                print(json.dumps(metadata, indent=2))
            case "doctor":
                configure_environment()
                info = environment()
                try:
                    import mlx.core as mx
                    info["metal_available"] = mx.metal.is_available()
                except ImportError as exc:
                    info["metal_available"] = False
                    info["metal_error"] = str(exc)
                print(json.dumps(info, indent=2))
                if not info["metal_available"] or not all(info["packages"].values()) or not info["tools"]["ffmpeg"]:
                    return 1
    except (ValueError, OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
