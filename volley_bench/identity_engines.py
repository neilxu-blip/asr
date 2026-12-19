"""Model-specific embedding extraction. Banks retain model/backend fingerprints."""
from datetime import UTC, datetime
from importlib.metadata import version
import json
from pathlib import Path
import shlex
import subprocess
from time import perf_counter
import wave

from .audio import ROOT, sha256, write_json
from .models import configure_environment


def command_log(directory, name, command, cwd=ROOT):
    directory = directory / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{name}"
    directory.mkdir(parents=True)
    record = {"command": list(map(str, command)), "shell_command": shlex.join(list(map(str, command))),
              "cwd": str(cwd), "started_utc": datetime.now(UTC).isoformat()}
    write_json(directory / "command.json", record)
    started = perf_counter()
    with (directory / "stdout.txt").open("w") as stdout, (directory / "stderr.txt").open("w") as stderr:
        try:
            code = subprocess.run(command, cwd=cwd, stdout=stdout, stderr=stderr).returncode
        except OSError as exc:
            stderr.write(str(exc))
            code = 127
    record.update(exit_code=code, wall_seconds=perf_counter()-started)
    write_json(directory / "command.json", record)
    if code:
        raise RuntimeError(f"Command failed with exit {code}. See {directory}")
    return directory


def parse_embedding(text):
    for index, character in enumerate(text):
        if character == "{":
            try:
                data, _ = json.JSONDecoder().raw_decode(text[index:])
            except ValueError:
                continue
            if "embedding" in data:
                return data["embedding"]
    raise ValueError("CLI returned no embedding JSON.")


def extract(dataset_path, model):
    configure_environment()
    dataset = json.loads(dataset_path.read_text())
    output = dataset_path.parent / f"{model}-embeddings.json"
    if output.exists():
        existing = json.loads(output.read_text())
        if existing["dataset_sha256"] != sha256(dataset_path):
            raise ValueError("Existing embedding bank belongs to another dataset. Use a fresh identity run.")
        for record in existing["records"]:
            if sha256(Path(record["path"])) != record["sha256"]:
                raise ValueError("An embedding bank's audio passage changed.")
        return output
    raw = dataset_path.parent / "raw"
    started = perf_counter()
    if model == "wespeaker":
        import numpy as np
        import torch
        from huggingface_hub import snapshot_download
        from pyannote.audio import Model, Inference
        model_id = "pyannote/wespeaker-voxceleb-resnet34-LM"
        snapshot = Path(snapshot_download(model_id, allow_patterns=["*.bin", "*.yaml", "*.json"]))
        checkpoint = snapshot / "pytorch_model.bin"
        inference = Inference(Model.from_pretrained(str(checkpoint)), window="whole", device=torch.device("cpu"))
        fingerprint = {"model": model_id, "revision": snapshot.name, "weights_sha256": sha256(checkpoint),
                       "backend": "pyannote.audio CPU", "pyannote_version": version("pyannote.audio"),
                       "torch_version": version("torch")}

        def embed(path):
            with wave.open(str(path), "rb") as audio:
                pcm = audio.readframes(audio.getnframes())
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            return inference({"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": 16000}).reshape(-1).tolist()
    else:
        help_log = command_log(raw, "speech-embed-help", ["speech", "embed-speaker", "--help"])
        if "redimnet2" not in (help_log / "stdout.txt").read_text():
            raise RuntimeError("Installed Speech-Swift has no ReDimNet2 embedding engine.")
        command_log(raw, "speech-version", ["brew", "list", "--versions", "speech"])
        fingerprint = {"model": "aufklarer/ReDimNet2-B6-CoreML", "backend": "Speech-Swift CoreML all compute units"}

        def embed(path):
            log = command_log(raw, "redimnet2", ["speech", "embed-speaker", str(path), "--engine", "redimnet2", "--json"])
            return parse_embedding((log / "stdout.txt").read_text())

    records = []
    for host, clips in dataset["hosts"].items():
        records.extend(dict(clip, kind="enrollment", host=host) for clip in clips)
    records.extend(dict(clip, kind="probe") for clip in dataset["passages"])
    embedded = []
    for record in records:
        path = Path(record["path"])
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Prepared passage changed: {path}")
        vector = embed(path)
        from .identity_match import unit
        vector = unit(vector)
        embedded.append(dict(record, embedding=vector))
    if not embedded:
        raise ValueError("No usable identity passages.")
    if model == "redimnet2":
        root = Path.home() / "Library/Caches/qwen3-speech/models/aufklarer/ReDimNet2-B6-CoreML"
        configs = sorted(root.rglob("config.json"))
        if not configs:
            raise RuntimeError("ReDimNet2 artifact metadata is unavailable.")
        fingerprint["artifact_config"] = json.loads(configs[-1].read_text())
        fingerprint["speech_release"] = subprocess.check_output(["brew", "list", "--versions", "speech"], text=True).strip()
    fingerprint.update(dimension=len(embedded[0]["embedding"]), preprocessing=dataset["preprocessing"])
    if any(len(r["embedding"]) != fingerprint["dimension"] for r in embedded):
        raise ValueError("Embedding dimensions changed within a model bank.")
    write_json(output, {"dataset_sha256": sha256(dataset_path), "fingerprint": fingerprint,
                        "records": embedded, "elapsed_seconds": perf_counter()-started})
    return output
