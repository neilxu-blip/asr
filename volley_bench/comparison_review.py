"""Normalize actual outputs and write side-by-side reviews without accuracy scores."""
import csv
import json
from pathlib import Path
import re

from .audio import write_json
from .compare import SUITE, align_words, reference
from .__main__ import timestamp


def latest(name):
    logs = sorted((SUITE / "raw").glob("*-" + name))
    return logs[-1] if logs else None


def record(name):
    folder = latest(name)
    return json.loads((folder / "command.json").read_text()) if folder else None


def swift_json(name):
    folder = latest(name)
    if not folder or record(name).get("exit_code") != 0:
        return None
    text = (folder / "stdout.txt").read_text()
    for match in re.finditer(r"\{", text):
        try:
            result, _ = json.JSONDecoder().raw_decode(text[match.start():])
        except ValueError:
            continue
        if "segments" in result and "num_speakers" in result:
            return result
    return None


def native_local():
    files = list((SUITE / "localscribe-output").glob("*.md"))
    if not files:
        return []
    text = files[0].read_text()
    pattern = r"\*\*(.+?)\*\* _\[([\d:]+) → ([\d:]+)\]_\s*(.*?)(?=\n\*\*|\Z)"
    def seconds(value):
        total = 0
        for part in value.split(":"):
            total = total*60 + int(part)
        return total
    return [{"speaker_id": s, "start": seconds(a)+180, "end": seconds(b)+180,
             "text": " ".join(t.split())} for s,a,b,t in re.findall(pattern, text, re.S)]


def build_results():
    results = []
    for engine in ("baseline", "community1", "nemotron3", "sortformer", "localscribe", "typewhisper"):
        for mode in ("auto", "fixed2"):
            item = {"engine": engine, "mode": mode, "timeline": [], "native_transcript": [],
                    "status_a": "N/A", "status_b": "N/A", "wall_a": None, "wall_b": None,
                    "detected_count": None, "note": ""}
            if engine == "baseline":
                path = SUITE / f"baseline-{mode}.json"
                if path.exists() and (record(f"baseline-{mode}") or {}).get("exit_code") == 0:
                    data = json.loads(path.read_text())
                    item.update(timeline=data["timeline"], native_transcript=data["native_transcript"],
                                status_a="tested", status_b="tested, shared native ASR pass",
                                wall_a=record(f"baseline-{mode}")["wall_seconds"],
                                wall_b=record(f"baseline-{mode}")["wall_seconds"]+record("reference")["wall_seconds"])
                else:
                    item["status_a"] = item["status_b"] = "blocked or pending, see raw logs"
            elif engine in ("community1", "nemotron3", "sortformer"):
                name = f"speech-{engine}-{mode}"
                data = swift_json(name)
                item["note"] = "Installed CLI exposes a timeline, with no native combined transcript for this diarizer."
                if data:
                    item.update(timeline=[{"start": s["start"]+180, "end": s["end"]+180,
                                           "speaker_id": f"S{s['speaker']}"} for s in data["segments"]],
                                status_a="tested", wall_a=record(name)["wall_seconds"])
                    cold = record(f"speech-{engine}-cold")
                    item["cold_wall_seconds"] = cold["wall_seconds"] if cold else None
                elif mode == "fixed2" and engine != "community1":
                    item["note"] += " Fixed speaker count is unsupported for this model in installed help."
                else:
                    item["status_a"] = "blocked or pending, see raw logs"
            elif engine == "localscribe":
                item["note"] = "Native English Whisper large-v3 plus sherpa-onnx; internal volume filters preserve time. No enrollment."
                if mode == "auto":
                    item["note"] += " CLI requires a speaker count."
                else:
                    timeline = SUITE / "localscribe-timeline.json"
                    if timeline.exists() and (record("localscribe-timeline") or {}).get("exit_code") == 0:
                        data = json.loads(timeline.read_text())
                        item.update(timeline=[{"start": s["start"]+180, "end": s["end"]+180,
                                               "speaker_id": s["speaker"]} for s in data["segments"]],
                                    status_a="tested", wall_a=record("localscribe-timeline")["wall_seconds"])
                    else:
                        item["status_a"] = "blocked or pending, see raw logs"
                    native = native_local()
                    if native and (record("localscribe-native") or {}).get("exit_code") == 0:
                        item.update(native_transcript=native, status_b="tested",
                                    wall_b=record("localscribe-native")["wall_seconds"])
                    else:
                        item["status_b"] = "blocked or pending, see raw logs"
            else:
                item["status_a"] = item["status_b"] = "manual pending, no actual result"
                item["note"] = "App and CLI absent. Install/release check and Premium access needed. See manual procedure."
                imported = SUITE / f"typewhisper-{mode}.json"
                if imported.exists():
                    data = json.loads(imported.read_text())
                    item.update(native_transcript=data["native_transcript"], status_b="tested, manual import",
                                wall_b=data.get("wall_seconds"))
                    if data.get("timeline"):
                        item.update(timeline=data["timeline"], status_a="tested, manual timeline import",
                                    wall_a=data.get("diarization_seconds"))
            if item["timeline"]:
                item["detected_count"] = len({s["speaker_id"] for s in item["timeline"]})
                item["words"] = align_words(reference()["words"], item["timeline"])
            elif item["native_transcript"]:
                item["detected_count"] = len({s["speaker_id"] for s in item["native_transcript"]})
            results.append(item)
    return results


def report():
    results = build_results()
    write_json(SUITE / "normalized.json", {"results": results})
    tested = [r for r in results if "words" in r]
    with (SUITE / "review-A.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_start", "source_end", "Qwen_word"] + [r["engine"]+"-"+r["mode"] for r in tested])
        for index, word in enumerate(reference()["words"]):
            writer.writerow([word["start"], word["end"], word["text"]] + [
                json.dumps({k:v for k,v in r["words"][index].items() if k not in ("text","start","end")}) for r in tested])
    lines = ["# Ten-minute speaker comparison", "", "Source interval 03:00–13:00. All normalized timestamps use original episode seconds. Speaker IDs are local to each result and carry no host identity.", "",
             "[Shared ten-minute WAV]("+json.loads((SUITE/"input.json").read_text())["path"]+")", "",
             "Comparison A holds the Qwen words and word timestamps fixed. The raw overlapping timelines are retained. The rule selects the speaker with the largest union of covered time within a word. Exact ties and gaps have no assigned speaker. Multiple candidates, less than 50% coverage, and zero-duration words are flagged ambiguous. Actual simultaneous activity is flagged separately. No timeline overlaps are removed.", "",
             "Comparison B uses each available native transcript. The Python baseline reuses its native ASR/alignment pass for the two count settings. Its B time is the sum of captured process walls for that pass and each native diarization/attribution run. LocalScribe B is its own Whisper output. Differences in ASR words are not scored as diarization errors.", "",
             "No human reference labels were supplied. No accuracy scores or ranking are calculated.", "",
             "## Run table", "", "Wall includes process startup and model loading. RTF is wall / 600 seconds. Speech-Swift timed rows use the second, cached invocation. Download-inclusive first invocations remain in raw logs and normalized.json. Hardware is MPS for Python and CoreML CPU+GPU for the three Swift models. LocalScribe uses MLX ASR and CPU sherpa-onnx.", "",
             "| Engine | Count mode | Detected | A wall / RTF | A status | B wall / RTF | B status |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    def timing(value):
        return f"{value:.2f}s / {value/600:.3f}" if value is not None else "N/A"
    for r in results:
        lines.append(f"| {r['engine']} | {r['mode']} | {r['detected_count'] if r['detected_count'] is not None else 'N/A'} | {timing(r['wall_a'])} | {r['status_a']} | {timing(r['wall_b'])} | {r['status_b']} |")
    lines += ["", "## Support and blockers", ""]
    for r in results:
        if r["note"]:
            lines.append(f"- {r['engine']} {r['mode']}. {r['note']}")
    lines += ["", "## Provenance", "", "Speech-Swift is the installed Homebrew 0.0.30 bottle. Its CLI has no working --version flag, so the captured Homebrew release and bottle checksum identify the binary. The separately captured upstream source revision documents the API inspection. LocalScribe source revision and its isolated dependency versions are recorded separately. Model identifiers and file hashes are in provenance/swift-model-inventory.json. The native Whisper snapshot revision is in the prefetch-whisper command output. Initial downloads, unsuccessful probes and all errors remain in raw/.", ""]
    ranges = [(180,210), (285,315), (420,450), (600,630), (635,665), (750,780)]
    for label in ("A", "B"):
        lines += ["", f"## Side-by-side review {label}", "", "The same timestamp windows are used across columns. Full A word details are in review-A.csv and normalized.json. B preserves native span text, which can extend outside a displayed review window.", ""]
        columns = tested if label == "A" else [r for r in results if r["native_transcript"]]
        lines.append("| Source range | " + " | ".join(r["engine"]+" "+r["mode"] for r in columns) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in columns) + " |")
        for start,end in ranges:
            cells = []
            for r in columns:
                spans = r["words"] if label == "A" else r["native_transcript"]
                selected = [s for s in spans if s["start"] < end and s["end"] > start]
                chunks = []
                for s in selected:
                    marker = "?" if s.get("ambiguous") else ""
                    who = s.get("speaker_id") or "UNASSIGNED"
                    if label == "A" and chunks and chunks[-1][0] == who+marker:
                        chunks[-1][1] += " " + s["text"]
                    else:
                        chunks.append([who+marker, s["text"]])
                cells.append("<br>".join(f"**{who}** {text}" for who,text in chunks).replace("|","\\|"))
            lines.append(f"| {timestamp(start)}–{timestamp(end)} | " + " | ".join(cells) + " |")
    (SUITE / "review.md").write_text("\n".join(lines)+"\n")
    print(SUITE / "review.md")


if __name__ == "__main__":
    report()
