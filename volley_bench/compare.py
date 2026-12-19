"""Capture local benchmark commands and build a common speaker review."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

from .audio import ROOT, prepare, write_json

SUITE = ROOT / "results" / "options-180-780"


def reference():
    log = sorted((SUITE / "raw").glob("*reference"))[-1]
    run = Path((log / "stdout.txt").read_text().strip().splitlines()[-1])
    return json.loads((run / "transcript.json").read_text())


def baseline(mode):
    """Reuse the one native Qwen pass, and retain both pyannote annotations."""
    from .models import configure_environment, prepare_models, DIARIZATION
    configure_environment()
    paths, _ = prepare_models(True, True)
    started = perf_counter()
    import torch
    from pyannote.audio import Pipeline
    from mlx_qwen3_asr.audio import load_audio_np
    from mlx_qwen3_asr.diarization import (
        _annotation_to_turns, diarize_word_segments, build_speaker_segments_from_turns,
    )
    audio = json.loads((SUITE / "input.json").read_text())
    data = reference()
    pipeline = Pipeline.from_pretrained(paths[DIARIZATION]).to(torch.device("mps"))
    wave = load_audio_np(audio["path"])
    options = {"num_speakers": 2} if mode == "fixed2" else {}
    output = pipeline({"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": 16000}, **options)
    torch.mps.synchronize()
    native_turns = _annotation_to_turns(output, duration=600)
    native_words = [{"text": w["text"], "start": w["start"]-180, "end": w["end"]-180} for w in data["words"]]
    labeled = diarize_word_segments(native_words, speaker_turns=native_turns)
    transcript = build_speaker_segments_from_turns(speaker_turns=native_turns, word_segments=labeled, language="English")
    regular = [{"start": float(turn.start)+180, "end": float(turn.end)+180, "speaker_id": str(speaker)}
               for turn, _, speaker in output.speaker_diarization.itertracks(yield_label=True)]
    native = [{"start": item["start"]+180, "end": item["end"]+180,
               "speaker_id": item["speaker"], "text": item["text"]} for item in transcript]
    write_json(SUITE / f"baseline-{mode}.json", {
        "timeline": regular, "native_transcript": native, "diarization_seconds": perf_counter()-started,
        "asr_alignment_seconds": data["timing"]["processing_seconds"],
        "method": "Native Qwen text/alignment reused once; upstream Community-1 exclusive attribution for end-to-end output. Regular overlapping annotation for comparison A.",
    })


def covered(intervals):
    """Union length, so duplicate tracks from one speaker cannot inflate coverage."""
    end, total = float("-inf"), 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop-max(start, end))
        end = max(end, stop)
    return total


def align_words(words, timeline):
    """Largest union overlap. Keep all candidates and flag ambiguous attribution."""
    output = []
    for word in words:
        start, end = word["start"], word["end"]
        intersections = {}
        for turn in timeline:
            left, right = max(start, turn["start"]), min(end, turn["end"])
            if right > left or (start == end and turn["start"] <= start < turn["end"]):
                intersections.setdefault(turn["speaker_id"], []).append((left, right))
        scores = {speaker: covered(parts) for speaker, parts in intersections.items()}
        best = max(scores.values(), default=0)
        winners = [s for s,v in scores.items() if abs(v-best) < 1e-9]
        primary = winners[0] if len(winners) == 1 else None
        simultaneous = any(min(b,d) > max(a,c) for s,parts in intersections.items()
                           for t,others in intersections.items() if s < t
                           for a,b in parts for c,d in others)
        output.append({"text": word["text"], "start": start, "end": end,
                       "speaker_id": primary, "candidates": scores,
                       "ambiguous": len(scores) != 1 or best < (end-start)*0.5 or start == end,
                       "overlap": simultaneous, "unassigned": not scores})
    return output


def local_timeline():
    sys.path.insert(0, str(ROOT / ".cache/tools/localscribe"))
    from dataclasses import asdict
    from localscribe.chunked_diar import diarize_and_identify
    audio = json.loads((SUITE / "input.json").read_text())
    started = perf_counter()
    segments, names = diarize_and_identify(audio["path"], num_speakers=2, known={})
    write_json(SUITE / "localscribe-timeline.json", {
        "segments": [asdict(s) for s in segments], "speaker_names": names,
        "diarization_seconds": perf_counter()-started,
    })


def capture(name, command, *, cwd=ROOT, env=None):
    folder = SUITE / "raw" / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{name}"
    folder.mkdir(parents=True)
    record = {"command": list(map(str, command)), "shell_command": shlex.join(list(map(str, command))),
              "cwd": str(cwd), "environment_overrides": env or {}, "started_utc": datetime.now(UTC).isoformat()}
    write_json(folder / "command.json", record)
    started = perf_counter()
    import os
    with (folder / "stdout.txt").open("w") as stdout, (folder / "stderr.txt").open("w") as stderr:
        try:
            result = subprocess.run(command, cwd=cwd, env=os.environ | (env or {}), stdout=stdout, stderr=stderr)
            code = result.returncode
        except OSError as exc:
            stderr.write(str(exc)+"\n")
            code = 127
    record.update(exit_code=code, wall_seconds=perf_counter()-started)
    write_json(folder / "command.json", record)
    print(folder, flush=True)
    return folder


def import_typewhisper(path, mode, wall, timeline=None):
    import shutil
    data = json.loads(path.read_text())
    segments = data.get("segments", [])
    if not segments or not all(s.get("speaker") for s in segments):
        raise ValueError("Export must contain nonempty timestamped segments with speaker labels.")
    if data.get("duration") is not None and abs(data["duration"]-600) > 1:
        raise ValueError("Export duration differs from the selected 600-second excerpt.")
    if wall <= 0:
        raise ValueError("Supply the measured positive wall time.")
    destination = SUITE / "manual-imports" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    destination.mkdir(parents=True)
    shutil.copyfile(path, destination / "native.json")
    native = [{"start": s["start"]+180, "end": s["end"]+180,
               "speaker_id": str(s["speaker"]), "text": s["text"]} for s in segments]
    turns = []
    if timeline:
        shutil.copyfile(timeline, destination / "timeline.json")
        turns = json.loads(timeline.read_text())
        turns = [{"start": s["start"]+180, "end": s["end"]+180,
                  "speaker_id": str(s["speaker"])} for s in turns]
    for span in native + turns:
        if not 180 <= span["start"] <= span["end"] <= 780:
            raise ValueError("All imported times must be excerpt-relative seconds within 0–600.")
    write_json(SUITE / f"typewhisper-{mode}.json", {
        "native_transcript": native, "timeline": turns, "wall_seconds": wall,
        "original_export": str(destination / "native.json"),
    })


def run_suite():
    """Resume sequential runs with cached software, retaining every command log."""
    audio = json.loads((SUITE / "input.json").read_text())
    python = str(ROOT / ".venv/bin/python")
    env = {"HF_HUB_CACHE": str(ROOT / ".cache/hub"), "HF_HUB_DISABLE_TELEMETRY": "1",
           "PYTORCH_ENABLE_MPS_FALLBACK": "0", "PYANNOTE_METRICS_ENABLED": "0"}

    def run(name, command, **options):
        logs = sorted((SUITE / "raw").glob("*-"+name))
        if logs and json.loads((logs[-1]/"command.json").read_text()).get("exit_code") == 0:
            print(f"Reusing completed {name}", flush=True)
            return
        capture(name, command, env=env, **options)

    run("reference", [python, "-m", "volley_bench", "run", audio["source"],
                      "--start", "180", "--end", "780", "--offline", "--asr-only"])
    for mode in ("auto", "fixed2"):
        run(f"baseline-{mode}", [python, "-m", "volley_bench.compare", "baseline", mode])
    help_log = capture("speech-diarize-help", ["speech", "diarize", "--help"])
    help_text = (help_log/"stdout.txt").read_text()
    for engine in ("community1", "nemotron3", "sortformer"):
        if engine not in help_text or f"--{engine}-compute-units" not in help_text:
            continue
        command = ["speech", "diarize", audio["path"], "--engine", engine, "--json",
                   f"--{engine}-compute-units", "gpu"]
        if engine == "nemotron3":
            command += ["--nemotron3-backend", "coreml"]
        run(f"speech-{engine}-cold", command)
        run(f"speech-{engine}-auto", command)
        if engine == "community1":
            run("speech-community1-fixed2", command+["--num-speakers", "2"])
    local = ROOT / ".cache/tools/localscribe"
    local_python = local / ".venv/bin/python"
    if local_python.exists():
        if (local / "personas/voiceprints.npz").exists():
            raise RuntimeError("LocalScribe checkout contains voiceprints. Use a fresh unenrolled tool checkout.")
        run("localscribe-timeline", [str(local_python), "-m", "volley_bench.compare", "local-timeline"])
        run("localscribe-native", [str(local_python), "-m", "localscribe", "transcribe", audio["path"],
                                   "--speakers", "2", "--language", "en", "--output-dir",
                                   str(SUITE/"localscribe-output")], cwd=local)
    from .comparison_review import report
    report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    base = commands.add_parser("baseline")
    base.add_argument("mode", choices=("auto", "fixed2"))
    commands.add_parser("local-timeline")
    commands.add_parser("run")
    commands.add_parser("report")
    imp = commands.add_parser("import-typewhisper")
    imp.add_argument("export", type=Path)
    imp.add_argument("--mode", choices=("auto", "fixed2"), required=True)
    imp.add_argument("--wall-seconds", type=float, required=True)
    imp.add_argument("--timeline", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("episode", type=Path)
    cap = commands.add_parser("capture")
    cap.add_argument("name")
    cap.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "run":
        run_suite()
    elif args.action == "report":
        from .comparison_review import report
        report()
    elif args.action == "import-typewhisper":
        import_typewhisper(args.export, args.mode, args.wall_seconds, args.timeline)
    elif args.action == "local-timeline":
        local_timeline()
    elif args.action == "baseline":
        baseline(args.mode)
    elif args.action == "prepare":
        SUITE.mkdir(parents=True, exist_ok=True)
        write_json(SUITE / "input.json", prepare(args.episode, 180, 780))
    else:
        command = args.command
        if command and command[0] == "--":
            command = command[1:]
        capture(args.name, command)


if __name__ == "__main__":
    main()
