"""Open-set host identification on fixed, anonymous podcast clusters."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys

from .audio import HOSTS, ROOT, decode, sha256, write_json
from .__main__ import timestamp
from .compare import align_words, covered
from .identity_data import prepare_identity
from .identity_engines import command_log, extract
from .identity_match import decide, freeze, load_policy, rank_clusters


def review(dataset_path, policies, verified_path=None):
    dataset = json.loads(dataset_path.read_text())
    verified = {}
    if verified_path:
        data = json.loads(verified_path.read_text())
        if data["dataset_sha256"] != sha256(dataset_path) or not set(data["hosts"].values()) <= HOSTS:
            raise ValueError("Verified names must refer to this exact dataset and known hosts.")
        verified = data["hosts"]
    output = dataset_path.parent
    audio = dataset["audio"]
    listen = output / "listen"
    listen.mkdir(exist_ok=True)
    for index, turn in enumerate(dataset["timeline"]):
        target = listen / f"turn-{index:03d}.wav"
        if not target.exists():
            start = max(audio["start_seconds"], turn["start"]-1)
            end = min(audio["start_seconds"]+audio["duration_seconds"], start+12, turn["end"]+1)
            decode(Path(audio["path"]), target, start-audio["start_seconds"], end-audio["start_seconds"])
    models = {}
    table = []
    for model in ("wespeaker", "redimnet2"):
        bank_path = output / f"{model}-embeddings.json"
        if not bank_path.exists():
            models[model] = {"status": "embedding extraction blocked; see raw logs"}
            continue
        bank = json.loads(bank_path.read_text())
        if bank["dataset_sha256"] != sha256(dataset_path):
            raise ValueError("Embedding bank belongs to a different cluster/passage dataset.")
        policy = load_policy(policies.get(model), dataset, bank)
        decisions = {speaker: decide(rank,policy) for speaker,rank in rank_clusters(dataset,bank).items()}
        models[model] = {"status": "scored" if all(r["complete_enrollment"] for r in decisions.values()) else "pending three-host enrollment",
                         "fingerprint": bank["fingerprint"], "policy_frozen": policy is not None,
                         "decisions": decisions, "embedding_seconds": bank["elapsed_seconds"]}
        for index, turn in enumerate(dataset["timeline"]):
            d = decisions[turn["speaker_id"]]
            table.append({"model": model, "start": turn["start"], "end": turn["end"],
                          "anonymous_speaker_id": turn["speaker_id"], "suggested_host": d["suggested_host"],
                          "runner_up": d["runner_up"], "score": d["score"], "runner_up_score": d["runner_up_score"],
                          "score_type": d["score_type"], "unknown_reason": d["unknown_reason"],
                          "verified_host": verified.get(turn["speaker_id"]),
                          "listen": str(listen / f"turn-{index:03d}.wav")})
        words = align_words(dataset["words"], dataset["timeline"])
        lines, named_words = [], []
        for word in words:
            speaker = word["speaker_id"]
            d = decisions.get(speaker)
            host = "UNKNOWN" if word["ambiguous"] or d is None else d["suggested_host"]
            state = "machine suggestion"
            if not word["ambiguous"] and speaker in verified:
                host, state = verified[speaker], "human verified cluster identity"
            item = dict(word, suggested_host=host, name_state=state,
                        unknown_reason="ambiguous_word_attribution" if word["ambiguous"] else d["unknown_reason"])
            named_words.append(item)
            label = f"{speaker or 'UNASSIGNED'} / {host} [{state}]"
            if lines and lines[-1][0] == label and len(lines[-1][3].split()) < 35:
                lines[-1][2], lines[-1][3] = word["end"], lines[-1][3]+" "+word["text"]
            else:
                lines.append([label, word["start"], word["end"], word["text"]])
        write_json(output / f"{model}-named.json", {"words": named_words, "model": model,
                                                   "dataset_sha256": sha256(dataset_path)})
        (output / f"{model}-named.txt").write_text("\n".join(
            f"[{timestamp(a)} – {timestamp(b)}] {label}  {text}" for label,a,b,text in lines)+"\n")
    native_status = output / "native-local/status.json"
    native_review = output / "native-local/review.json"
    write_json(output / "review.json", {"dataset_sha256": sha256(dataset_path), "audio": audio, "models": models, "rows": table,
                                        "candidates": sorted(HOSTS),
                                        "native_local_rows": json.loads(native_review.read_text())["rows"] if native_review.exists() else [],
                                        "native_paths": {
                                            "python": "Original anonymous native transcript retained in native-python.json. Named output is the identity wrapper.",
                                            "speech_swift": "Embedding CLI has no native named transcript; controlled wrapper only.",
                                            "localscribe": json.loads(native_status.read_text()) if native_status.exists() else "Pending three-host enrollment. native-local command preserves native anchored clustering and native names separately.",
                                            "typewhisper": "Manual/not tested. App absent at the last comparison; saved profiles require local access and Premium."}})
    write_json(output / "native-python.json", {"segments": dataset["native_transcript"]})
    if table:
        with (output / "review.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    notes = ["# Host identity review", "", "All three hosts remain candidates for every cluster. Scores are cosine similarities. Human-verified names and machine suggestions are stored separately.", "",
             "Embedding inference has run where indicated. Named identification remains pending if labeled enrollment or a frozen development policy is missing. No absent-host or unknown-speaker test result is implied by UNKNOWN outputs.", "",
             "| Model | Status | Frozen policy |", "| --- | --- | --- |"]
    for model, data in models.items():
        notes.append(f"| {model} | {data['status']} | {data.get('policy_frozen', False)} |")
    notes += ["", "## Selected shared passages", "", "These are disjoint and overlap-excluded according to diarization, pending human listening checks.", ""]
    if native_status.exists():
        notes += ["[Separate native LocalScribe review](native-local/review.csv)", ""]
    notes.extend(f"- {p['speaker_id']} {timestamp(p['start'])}–{timestamp(p['end'])}. [Listen]({p['path']})" for p in dataset["passages"])
    notes += ["", "## Turn review", "", "Preview links play up to 12 seconds starting one second before a turn. The full shared WAV remains available for longer review.", "",
              "| Model | Source time | Anonymous ID | Suggested | Runner-up | Cosine | UNKNOWN reason | Verified | Listen |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in table:
        score = f"{row['score']:.4f}" if row["score"] is not None else "N/A"
        notes.append(f"| {row['model']} | {timestamp(row['start'])}–{timestamp(row['end'])} | {row['anonymous_speaker_id']} | {row['suggested_host']} | {row['runner_up'] or 'N/A'} | {score} | {row['unknown_reason']} | {row['verified_host'] or ''} | [Listen]({row['listen']}) |")
    (output / "review.md").write_text("\n".join(notes)+"\n")
    write_json(output / "test-status.json", {
        "enrollment": "available" if all(dataset["hosts"].values()) else "pending labeled enrollment for all three hosts",
        "development": "frozen policies supplied per model" if any(policies.values()) else "no development data or frozen thresholds supplied",
        "absent_host": "not run; needs independently verified absence labels and enrolled hosts",
        "unknown_speaker": "not run; no independently verified ad, guest or interview interval supplied",
        "localscribe_native": "result exists" if native_status.exists() else "pending three-host enrollment",
        "typewhisper": "manual/not tested; profiles require installed app and eligible Premium access",
    })
    print(output / "review.md")


def audit(review_path, labels_path, output):
    data = json.loads(review_path.read_text())
    labels = json.loads(labels_path.read_text())
    if data["dataset_sha256"] != labels["dataset_sha256"] or labels["absent_host"] not in HOSTS:
        raise ValueError("Absence labels must be independently verified for this dataset.")
    if labels.get("human_verified") is not True:
        raise ValueError("Audit needs explicitly human-verified test annotations.")
    for interval in labels.get("unknown_intervals", []):
        if interval.get("human_verified") is not True:
            raise ValueError("Unknown-speaker intervals must be independently verified.")
        if not data["audio"]["start_seconds"] <= interval["start"] < interval["end"] <= data["audio"]["start_seconds"]+data["audio"]["duration_seconds"]:
            raise ValueError("Unknown-speaker interval is outside this held-out dataset.")
    reports = {}
    for model, metadata in data["models"].items():
        if metadata["status"] != "scored":
            reports[model] = {"status": "not run, three-host enrollment missing"}
            continue
        rows = [r for r in data["rows"] if r["model"] == model]
        wrong = [r for r in rows if r["suggested_host"] == labels["absent_host"]]
        unknown_tests = []
        for interval in labels.get("unknown_intervals", []):
            matches = [r for r in rows if r["suggested_host"] != "UNKNOWN" and r["start"] < interval["end"] and r["end"] > interval["start"]]
            unknown_tests.append({"interval": interval, "false_name_intervals": matches,
                                  "false_name_seconds": covered([(max(r["start"], interval["start"]), min(r["end"], interval["end"])) for r in matches])})
        reports[model] = {"status": "measured" if metadata["policy_frozen"] else "limited, no frozen policy so names withheld",
                          "absent_host": labels["absent_host"], "incorrect_intervals": wrong,
                          "incorrect_seconds": covered([(r["start"],r["end"]) for r in wrong]),
                          "unknown_speaker_tests": unknown_tests}
    if data.get("native_local_rows"):
        wrong = [r for r in data["native_local_rows"] if r["raw_native_suggestion"] == labels["absent_host"]]
        reports["localscribe-native"] = {
            "status": "raw native suggestions audited; upstream threshold uncalibrated here",
            "absent_host": labels["absent_host"], "incorrect_intervals": wrong,
            "incorrect_seconds": covered([(r["start"],r["end"]) for r in wrong]),
            "unknown_speaker_tests": [{"interval": interval, "false_name_intervals": [
                r for r in data["native_local_rows"] if r["raw_native_suggestion"] != "UNKNOWN"
                and r["start"] < interval["end"] and r["end"] > interval["start"]]}
                for interval in labels.get("unknown_intervals", [])],
        }
    write_json(output, {"dataset_sha256": data["dataset_sha256"], "models": reports})


def native_local(dataset_path, speakers):
    """Isolated native enrollment/ID. Never narrow the identity candidate set."""
    dataset = json.loads(dataset_path.read_text())
    if not all(dataset["hosts"][host] for host in HOSTS) or not dataset["prepared_enrollment"]:
        raise ValueError("Native LocalScribe needs real labeled enrollment for all three hosts.")
    root = dataset_path.parent / "native-local"
    if root.exists():
        raise ValueError("Native result directory already exists. Use a fresh identity run.")
    root.mkdir()
    source = ROOT / ".cache/tools/localscribe"
    shutil.copytree(source / "localscribe", root / "localscribe", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "models").symlink_to(source / "models", target_is_directory=True)
    (root / "personas").mkdir()
    python = str(source / ".venv/bin/python")
    samples = dataset["native_enrollment_clips"]
    for sample in samples:
        if sha256(Path(sample["path"])) != sample["sha256"]:
            raise ValueError("Native enrollment clip changed after dataset preparation.")
    for host in sorted(HOSTS):
        clips = [s["path"] for s in samples if s["host"] == host]
        command_log(root / "raw", f"enroll-{host.replace(' ','-')}",
                    [python,"-m","localscribe","enroll","--name",host,*clips], cwd=root)
    native_log = command_log(root / "raw", "native-identify", [python,"-m","localscribe","transcribe",dataset["audio"]["path"],
                "--speakers",str(speakers),"--language","en","--output-dir",str(root/"output")], cwd=root)
    names = dict(re.findall(r"^\s*(speaker_\d+) -> (.+)$", (native_log/"stdout.txt").read_text(), re.M))
    inverse = {name: speaker for speaker,name in names.items()}
    markdown = next((root/"output").glob("*.md")).read_text()
    rows, lines = [], ["Native LocalScribe machine suggestions, unverified. Upstream threshold 0.5 is uncalibrated here.", ""]
    for name,start,end,text in re.findall(r"\*\*(.+?)\*\* _\[([\d:]+) → ([\d:]+)\]_\s*(.*?)(?=\n\*\*|\Z)", markdown, re.S):
        def native_seconds(value):
            total = 0
            for part in value.split(":"):
                total = total*60+int(part)
            return total+dataset["audio"]["start_seconds"]
        a,b = native_seconds(start),native_seconds(end)
        row = {"start": a, "end": b, "anonymous_speaker_id": inverse.get(name, "UNEXPORTED"),
               "suggested_host": "UNKNOWN", "raw_native_suggestion": name if name in HOSTS else "UNKNOWN",
               "runner_up": None, "score": None, "unknown_reason": "native_identity_margin_unavailable",
               "name_state": "native machine suggestion, unverified"}
        rows.append(row)
        lines.append(f"[{timestamp(a)} – {timestamp(b)}] {row['anonymous_speaker_id']} / {row['raw_native_suggestion']} [native machine suggestion, unverified]  {' '.join(text.split())}")
    write_json(root/"review.json", {"rows": rows})
    if not rows:
        raise ValueError("Native LocalScribe produced no readable speaker-attributed turns. Raw outputs are preserved.")
    with (root/"review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root/"named-unverified.txt").write_text("\n".join(lines)+"\n")
    write_json(root / "status.json", {"status": "native result exists, machine names unverified",
               "candidates": sorted(HOSTS), "native_identity_threshold": 0.5,
               "limitation": "Native threshold is upstream default, uncalibrated here. Native anchored clustering uses max(requested speakers, enrolled profiles), and native naming suppresses reused names. No runner-up scores are exported. Inspect the native result separately from the fixed-cluster comparison."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--suite", type=Path, default=ROOT/"results/options-180-780")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--enrollment", type=Path)
    prep.add_argument("--role", choices=("evaluation","development"), default="evaluation")
    emb = sub.add_parser("embed")
    emb.add_argument("dataset", type=Path)
    emb.add_argument("--model", choices=("wespeaker","redimnet2"), required=True)
    run = sub.add_parser("run")
    rev = sub.add_parser("review")
    for command in (run,rev):
        command.add_argument("dataset", type=Path)
        command.add_argument("--wespeaker-policy", type=Path)
        command.add_argument("--redimnet2-policy", type=Path)
        command.add_argument("--verified", type=Path)
    cal = sub.add_parser("freeze")
    cal.add_argument("cases", type=Path)
    cal.add_argument("output", type=Path)
    check = sub.add_parser("audit")
    check.add_argument("review", type=Path)
    check.add_argument("labels", type=Path)
    check.add_argument("output", type=Path)
    native = sub.add_parser("native-local")
    native.add_argument("dataset", type=Path)
    native.add_argument("--speakers", type=int, required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            print(prepare_identity(args.suite.resolve(), args.output.resolve(), args.enrollment, args.role))
        elif args.action == "embed":
            print(extract(args.dataset.resolve(), args.model))
        elif args.action == "freeze":
            freeze(args.cases.resolve(), args.output.resolve())
        elif args.action == "audit":
            audit(args.review, args.labels, args.output)
        elif args.action == "native-local":
            if args.speakers < 1:
                raise ValueError("Speaker count must be positive.")
            native_local(args.dataset.resolve(), args.speakers)
        else:
            dataset = args.dataset.resolve()
            if args.action == "run":
                for model in ("wespeaker","redimnet2"):
                    try:
                        command_log(dataset.parent/"raw", model, [sys.executable,"-m","volley_bench.identification","embed",str(dataset),"--model",model])
                    except RuntimeError as exc:
                        print(str(exc), file=sys.stderr)
            review(dataset, {"wespeaker": args.wespeaker_policy, "redimnet2": args.redimnet2_policy}, args.verified)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
