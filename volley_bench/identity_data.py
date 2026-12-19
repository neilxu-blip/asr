"""Shared, time-aligned identity passages with explicit enrollment provenance."""
import json
from pathlib import Path
import wave

from .audio import HOSTS, decode, duration, enroll, sha256, write_json

PREPROCESS = "mono-16000-pcm16-six-second-windows-v1"


def clean_regions(timeline, speaker):
    regions = []
    for turn in timeline:
        if turn["speaker_id"] != speaker:
            continue
        pieces = [(turn["start"] + 0.25, turn["end"] - 0.25)]
        for other in timeline:
            if other["speaker_id"] == speaker:
                continue
            next_pieces = []
            for start, end in pieces:
                if other["end"] <= start or other["start"] >= end:
                    next_pieces.append((start, end))
                else:
                    next_pieces.extend([(start, min(end, other["start"] - 0.25)),
                                        (max(start, other["end"] + 0.25), end)])
            pieces = [(a, b) for a, b in next_pieces if b > a]
        regions.extend(pieces)
    return sorted(set(regions), key=lambda region: (-(region[1]-region[0]), region[0]))


def choose_passages(timeline, maximum=5):
    selected = []
    for speaker in sorted({t["speaker_id"] for t in timeline}):
        regions = clean_regions(timeline, speaker)
        candidates = []
        for region, (start, end) in enumerate(regions):
            count = int((end - start) // 6)
            for index in range(count):
                center = start + (index + 0.5) * ((end-start) / count)
                candidates.append((index, region, center-3, center+3))
        kept = []
        for _, _, start, end in sorted(candidates):
            if all(end <= a or start >= b for a, b in kept):
                kept.append((start, end))
            if len(kept) >= maximum:
                break
        selected.extend({"speaker_id": speaker, "start": a, "end": b} for a, b in sorted(kept))
    return selected


def six_second_clips(source, output, prefix):
    """Same PCM preprocessing for enrollment and probes; retain true duration."""
    seconds = duration(source)
    with wave.open(str(source), "rb") as audio:
        pcm = audio.readframes(audio.getnframes())
    clips = []
    for index, offset in enumerate(range(0, len(pcm), 6 * 16000 * 2)):
        samples = pcm[offset:offset+6*16000*2]
        real_duration = len(samples) / (16000*2)
        if real_duration < 2:
            continue
        repeated = (samples * (6*16000*2 // len(samples)+1))[:6*16000*2]
        path = output / f"{prefix}-{index:03d}.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(repeated)
        clips.append({"path": str(path), "sha256": sha256(path), "real_speech_seconds": real_duration,
                      "repeated_to_six_seconds": real_duration < 6})
    return clips


def prepare_identity(suite, output, manifest=None, role="evaluation"):
    if output.exists():
        raise ValueError(f"Use a new output directory to preserve the existing run: {output}")
    audio = json.loads((suite / "input.json").read_text())
    baseline = json.loads((suite / "baseline-auto.json").read_text())
    reference = json.loads((suite / "reference.json").read_text())
    if audio["source_sha256"] != sha256(Path(audio["source"])):
        raise ValueError("Source audio changed since diarization.")
    prepared_enrollment = enroll(manifest) if manifest else None
    output.mkdir(parents=True)
    clips_dir = output / "passages"
    clips_dir.mkdir()
    passages = choose_passages(baseline["timeline"])
    for index, passage in enumerate(passages):
        path = clips_dir / f"cluster-{index:03d}.wav"
        decode(Path(audio["path"]), path, passage["start"]-audio["start_seconds"],
               passage["end"]-audio["start_seconds"])
        passage.update(path=str(path), sha256=sha256(path))
    hosts = {host: [] for host in sorted(HOSTS)}
    enrollment_sources = []
    native_clips = []
    if prepared_enrollment:
        samples = json.loads((prepared_enrollment / "samples.json").read_text())["samples"]
        for index, sample in enumerate(samples):
            enrollment_sources.append(sample["source_episode_sha256"])
            native_clips.append({"host": sample["host"], "path": str(prepared_enrollment / sample["clip"]),
                                 "sha256": sha256(prepared_enrollment / sample["clip"])})
            hosts[sample["host"]].extend(six_second_clips(
                prepared_enrollment / sample["clip"], clips_dir, f"enrollment-{index:03d}",
            ))
        ownership = {}
        for host, clips in hosts.items():
            unique = {}
            for clip in clips:
                owner = ownership.setdefault(clip["sha256"], host)
                if owner != host:
                    raise ValueError("Identical enrollment audio was labeled as two different hosts.")
                unique[clip["sha256"]] = clip
            hosts[host] = list(unique.values())
    write_json(output / "dataset.json", {
        "role": role, "audio": audio, "preprocessing": PREPROCESS,
        "timeline": baseline["timeline"], "native_transcript": baseline["native_transcript"],
        "words": reference["words"], "candidates": sorted(HOSTS), "hosts": hosts,
        "enrollment_sources": sorted(set(enrollment_sources)),
        "prepared_enrollment": str(prepared_enrollment) if prepared_enrollment else None,
        "native_enrollment_clips": native_clips,
        "passages": passages,
        "selection": "Diarization-only exclusivity, 250ms edge/overlap guard, up to five disjoint six-second windows per anonymous cluster. Cleanliness is a machine estimate pending listening.",
    })
    return output / "dataset.json"
