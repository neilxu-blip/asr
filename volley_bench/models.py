import os
from pathlib import Path
import sys
from time import perf_counter

from .audio import ROOT


ASR = "Qwen/Qwen3-ASR-1.7B"
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
DIARIZATION = "pyannote/speaker-diarization-community-1"
QWEN_FILES = ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json")
SNAPSHOTS = {
    ASR: ("7278e1e70fe206f11671096ffdd38061171dd6e5",
          (*QWEN_FILES, "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")),
    ALIGNER: ("c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
              (*QWEN_FILES, "model.safetensors")),
    DIARIZATION: ("3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
                  ("config.yaml", "embedding/pytorch_model.bin", "segmentation/pytorch_model.bin",
                   "plda/plda.npz", "plda/xvec_transform.npz")),
}
GATE_HELP = (
    f"Accept the model terms at https://huggingface.co/{DIARIZATION}, "
    "create a read token at https://huggingface.co/settings/tokens, "
    "then enter it locally with `uv run --locked hf auth login --format human`."
)


def configure_environment() -> None:
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".cache" / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(ROOT / ".cache" / "xet"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"


def fetch_model(repo: str, offline: bool) -> tuple[str, dict]:
    from huggingface_hub import get_token, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError

    started = perf_counter()
    revision, files = SNAPSHOTS[repo]
    options = {"revision": revision, "allow_patterns": list(files)}
    try:
        path = Path(snapshot_download(repo, **options, local_files_only=True))
    except LocalEntryNotFoundError:
        path = None
    cached = path is not None and all((path / name).is_file() for name in files)
    if not cached:
        if offline:
            raise RuntimeError(f"Missing local weights for {repo}. Run the `models` command online first.")
        token = False
        if repo == DIARIZATION:
            token = os.environ.get("PYANNOTE_AUTH_TOKEN") or get_token()
            if not token:
                raise RuntimeError(GATE_HELP)
        print(f"Fetching weights for {repo}", file=sys.stderr, flush=True)
        try:
            path = Path(snapshot_download(repo, **options, token=token))
        except GatedRepoError:
            raise RuntimeError(GATE_HELP) from None
        except HfHubHTTPError as exc:
            if repo == DIARIZATION and exc.response.status_code in {401, 403}:
                raise RuntimeError(GATE_HELP) from None
            raise
        if not all((path / name).is_file() for name in files):
            raise RuntimeError(f"Incomplete model snapshot for {repo} at {revision}.")
    return str(path), {
        "repo": repo, "revision": revision, "cached": cached,
        "acquisition_seconds": perf_counter() - started,
    }


def prepare_models(diarize: bool, offline: bool) -> tuple[dict, dict]:
    configure_environment()
    repos = (DIARIZATION, ASR, ALIGNER) if diarize else (ASR, ALIGNER)
    paths, metadata = {}, {}
    for repo in repos:
        paths[repo], metadata[repo] = fetch_model(repo, offline)
    return paths, metadata
