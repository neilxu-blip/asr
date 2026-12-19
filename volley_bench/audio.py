import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
import tomllib
from uuid import uuid4
import wave


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RATE = 16_000
HOSTS = {"Host A", "Host B", "Host C"}


def seconds(value: str | float) -> float:
    parts = str(value).split(":")
    try:
        if len(parts) == 1:
            parsed = float(parts[0])
        else:
            hours, minutes, remainder = (float(part) for part in parts)
            if (hours < 0 or not hours.is_integer() or not minutes.is_integer()
                    or not 0 <= minutes < 60 or not 0 <= remainder < 60):
                raise ValueError
            parsed = hours * 3600 + minutes * 60 + remainder
        if not math.isfinite(parsed) or parsed < 0:
            raise ValueError
    except ValueError:
        raise ValueError(f"Expected nonnegative seconds or HH:MM:SS.sss, got {value!r}") from None
    return round(parsed, 6)


def check_interval(start: float, end: float | None) -> None:
    if end is not None and round(end * RATE) <= round(start * RATE):
        raise ValueError("End must be at least one audio sample after start.")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def duration(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, RATE, 2):
            raise ValueError(f"Expected mono 16 kHz signed 16-bit PCM: {path}")
        if not audio.getnframes():
            raise ValueError(f"No audio in requested interval: {path}")
        return audio.getnframes() / RATE


def decode(source: Path, target: Path, start: float, end: float | None) -> float:
    check_interval(start, end)
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-n"]
    # Input seeking is sample-accurate when FFmpeg transcodes (the default accurate seek).
    command += ["-ss", f"{start:.6f}", "-i", str(source)]
    if end is not None:
        command += ["-t", f"{end - start:.6f}"]
    command += ["-map", "0:a:0", "-map_metadata", "-1", "-fflags", "+bitexact", "-ac", "1", "-ar", str(RATE),
                "-c:a", "pcm_s16le", str(target)]
    subprocess.run(command, check=True)
    return duration(target)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


class AudioSources:
    """Keep the enrollment/evaluation split across commands and concurrent runs."""

    def __enter__(self):
        directory = ROOT / "data"
        directory.mkdir(exist_ok=True)
        self.path = directory / ".benchmark-sources.json"
        self.lock = (directory / ".benchmark-sources.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX)
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.sources = {role: set(data[role]) for role in ("enrollment", "evaluation")}
            else:
                self.sources = {"enrollment": set(), "evaluation": set()}
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, *_):
        self.lock.close()

    def check(self, role: str, files: dict[str, Path]) -> None:
        opposite = "evaluation" if role == "enrollment" else "enrollment"
        for digest, path in files.items():
            if digest in self.sources[opposite]:
                raise ValueError(f"Audio already reserved for {opposite}: {path}. Use a different recording.")

    def record(self, role: str, files: dict[str, Path]) -> None:
        self.check(role, files)
        if self.sources[role].issuperset(files):
            return
        self.sources[role].update(files)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as staging:
            temp = Path(staging) / self.path.name
            write_json(temp, {role: sorted(hashes) for role, hashes in self.sources.items()})
            temp.replace(self.path)


def cache_wav(source: Path, target: Path, start: float, end: float | None,
              sources: AudioSources, original: dict[str, Path]) -> tuple[float, bool, float]:
    if target.is_file():
        sources.record("evaluation", original | {sha256(target): target})
        return duration(target), True, 0.0
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        temp = Path(staging) / "input.wav"
        started = perf_counter()
        audio_duration = decode(source, temp, start, end)
        elapsed = perf_counter() - started
        sources.record("evaluation", original | {sha256(temp): target})
        temp.replace(target)
    return audio_duration, False, elapsed


def prepare(source: Path, start: float, end: float | None) -> dict:
    check_interval(start, end)
    source = source.expanduser().resolve(strict=True)
    digest = sha256(source)
    episode_wav = RESULTS / "inputs" / digest / "episode.wav"
    start_frame = round(start * RATE)
    end_frame = round(end * RATE) if end is not None else None
    start = start_frame / RATE
    with AudioSources() as sources:
        original = {digest: source}
        sources.check("evaluation", original)
        audio_duration, cached, decode_seconds = cache_wav(
            source, episode_wav, 0.0, None, sources, original,
        )
        path = episode_wav
        excerpt_seconds = 0.0
        if start_frame or end_frame is not None:
            end_label = str(end_frame) if end_frame is not None else "eof"
            path = episode_wav.with_name(f"samples-{start_frame}-{end_label}.wav")
            aligned_end = end_frame / RATE if end_frame is not None else None
            audio_duration, cached, excerpt_seconds = cache_wav(
                episode_wav, path, start, aligned_end, sources, original,
            )
    return {
        "source": str(source), "source_sha256": digest, "path": str(path),
        "start_seconds": start, "requested_end_seconds": end,
        "duration_seconds": audio_duration, "sample_rate": RATE,
        "cached": cached, "decode_seconds": decode_seconds, "excerpt_seconds": excerpt_seconds,
    }


def read_samples(manifest: Path) -> list[dict]:
    with manifest.open("rb") as stream:
        entries = tomllib.load(stream).get("samples")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Enrollment manifest needs at least one [[samples]] entry per host.")

    samples = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each enrollment sample must be a TOML table.")
        host = entry.get("host")
        if not isinstance(host, str) or host not in HOSTS:
            raise ValueError(f"Expected Host A, Host B or Host C, got {host!r}")
        fields = set(entry) - {"host"}
        if fields == {"episode", "start", "end"}:
            source = parent = manifest.parent / entry["episode"]
            start, end = seconds(entry["start"]), seconds(entry["end"])
        elif fields == {"clip", "source_episode"}:
            source = manifest.parent / entry["clip"]
            parent = manifest.parent / entry["source_episode"]
            start, end = 0.0, None
        elif fields == {"clip", "standalone"} and entry["standalone"] is True:
            source = parent = manifest.parent / entry["clip"]
            start, end = 0.0, None
        else:
            raise ValueError(f"{host} requires episode/start/end or clip with source_episode or standalone=true.")
        check_interval(start, end)
        samples.append({"host": host, "source": source.resolve(strict=True),
                        "source_episode": parent.resolve(strict=True), "start": start, "end": end})
    if {sample["host"] for sample in samples} != HOSTS:
        raise ValueError("Add at least one sample each for Host A, Host B and Host C.")
    return samples


def enroll(manifest: Path) -> Path:
    samples = read_samples(manifest.expanduser().resolve(strict=True))
    inputs = {sample[key] for sample in samples for key in ("source", "source_episode")}
    fingerprints = {path: sha256(path) for path in inputs}
    files = {digest: path for path, digest in fingerprints.items()}
    parent = ROOT / "enrollment" / "prepared"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / uuid4().hex[:12]
    with AudioSources() as sources, tempfile.TemporaryDirectory(dir=parent) as staging:
        sources.check("enrollment", files)
        clips = []
        for index, sample in enumerate(samples, 1):
            name = f"{sample['host'].lower().replace(' ', '-')}-{index:02d}.wav"
            target = Path(staging) / name
            audio_duration = decode(sample["source"], target, sample["start"], sample["end"])
            files[sha256(target)] = output / name
            clips.append({
                **sample, "clip": name, "duration_seconds": audio_duration,
                "source": str(sample["source"]), "source_episode": str(sample["source_episode"]),
                "source_episode_sha256": fingerprints[sample["source_episode"]],
            })
        write_json(Path(staging) / "samples.json", {"samples": clips})
        sources.record("enrollment", files)
        Path(staging).rename(output)
    return output
