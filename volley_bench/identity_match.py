"""Independent open-set matching and development-only policy freezing."""
import hashlib
import json
import math

from .audio import HOSTS, sha256, write_json


def unit(vector):
    if not vector or not all(math.isfinite(v) for v in vector):
        raise ValueError("Embedding must be nonempty and finite.")
    norm = math.sqrt(sum(v*v for v in vector))
    if norm < 1e-10:
        raise ValueError("Embedding has zero norm.")
    return [v/norm for v in vector]


def cosine(a, b):
    return sum(x*y for x,y in zip(unit(a), unit(b), strict=True))


def enrollment_key(bank):
    samples = sorted((r["host"], r["sha256"]) for r in bank["records"] if r["kind"] == "enrollment")
    return hashlib.sha256(json.dumps([bank["fingerprint"], samples], sort_keys=True).encode()).hexdigest()


def rank_clusters(dataset, bank):
    profiles = {}
    for host in sorted(HOSTS):
        vectors = [unit(r["embedding"]) for r in bank["records"] if r.get("host") == host]
        if vectors:
            profiles[host] = unit([sum(values)/len(vectors) for values in zip(*vectors, strict=True)])
    results = {}
    for speaker in sorted({t["speaker_id"] for t in dataset["timeline"]}):
        probes = [r["embedding"] for r in bank["records"] if r.get("speaker_id") == speaker]
        per_passage = [{host: cosine(probe, profile) for host,profile in profiles.items()} for probe in probes]
        scores = {host: sum(p[host] for p in per_passage)/len(probes) for host in profiles} if probes else {}
        ranked = sorted(scores, key=lambda host: (-scores[host], host))
        top = ranked[0] if ranked else None
        runner = ranked[1] if len(ranked)>1 else None
        results[speaker] = {
            "best_candidate": top, "runner_up": runner, "score": scores.get(top),
            "runner_up_score": scores.get(runner),
            "margin": scores[top]-scores[runner] if runner else None,
            "scores": {host: scores.get(host) for host in sorted(HOSTS)},
            "passage_count": len(probes),
            "consistent": bool(top) and all(max(p, key=p.get) == top for p in per_passage),
            "complete_enrollment": set(profiles) == HOSTS,
        }
    return results


def decide(rank, policy):
    reason = ""
    if not rank["complete_enrollment"]:
        reason = "missing_enrollment_for_one_or_more_of_all_three_hosts"
    elif not policy:
        reason = "no_frozen_development_policy"
    elif rank["passage_count"] < policy["min_passages"]:
        reason = "insufficient_clean_passages"
    elif not rank["consistent"]:
        reason = "inconsistent_passage_matches"
    elif rank["score"] < policy["min_score"]:
        reason = "weak_similarity"
    elif rank["margin"] <= policy["min_margin"]:
        reason = "ambiguous_top_two"
    return {**rank, "suggested_host": "UNKNOWN" if reason else rank["best_candidate"],
            "unknown_reason": reason, "score_type": "mean cosine similarity, not a probability"}


def load_policy(path, dataset, bank):
    if path is None:
        return None
    policy = json.loads(path.read_text())
    if policy.get("fingerprint") != bank["fingerprint"] or policy.get("enrollment_key") != enrollment_key(bank):
        raise ValueError("Frozen policy belongs to another model, backend, preprocessing or enrollment bank.")
    if dataset["audio"]["source_sha256"] in policy["development_sources"]:
        raise ValueError("Held-out source was used during development calibration.")
    if not policy.get("development_only"):
        raise ValueError("Policy was not frozen by the development-only calibration command.")
    if not (-1 <= policy["min_score"] <= 1 and 0 <= policy["min_margin"] <= 2 and policy["min_passages"] >= 1):
        raise ValueError("Invalid frozen thresholds.")
    return policy


def freeze(cases_path, output):
    """Select a zero-false-name operating point on labeled development clusters."""
    if output.exists():
        raise ValueError("Frozen policies are immutable. Choose a new output path.")
    cases = json.loads(cases_path.read_text())["cases"]
    samples, sources, fingerprint, key, counts, case_hashes = [], set(), None, None, {}, []
    for case in cases:
        dataset_path = (cases_path.parent / case["dataset"]).resolve()
        bank_path = (cases_path.parent / case["embeddings"]).resolve()
        dataset, bank = json.loads(dataset_path.read_text()), json.loads(bank_path.read_text())
        if dataset["role"] != "development" or bank["dataset_sha256"] != sha256(dataset_path):
            raise ValueError("Calibration accepts only intact development datasets.")
        if dataset["audio"]["source_sha256"] in dataset["enrollment_sources"]:
            raise ValueError("Development and enrollment sources overlap.")
        if fingerprint is not None and (fingerprint != bank["fingerprint"] or key != enrollment_key(bank)):
            raise ValueError("Development cases must use the same model/backend and three-host enrollment bank.")
        fingerprint, key = bank["fingerprint"], enrollment_key(bank)
        sources.add(dataset["audio"]["source_sha256"])
        case_hashes.append({"dataset": sha256(dataset_path), "embeddings": sha256(bank_path)})
        ranked = rank_clusters(dataset, bank)
        for speaker, label in case["labels"].items():
            if label not in HOSTS | {"UNKNOWN"}:
                raise ValueError("Development labels must be a host or UNKNOWN.")
            rank = ranked[speaker]
            if not rank["complete_enrollment"]:
                raise ValueError("All three enrolled hosts are required for calibration.")
            counts[label] = counts.get(label,0)+1
            samples.append((rank,label))
    if not HOSTS | {"UNKNOWN"} <= counts.keys():
        raise ValueError("Insufficient development coverage. Include all three hosts and an independently labeled unknown speaker.")
    scores = sorted({-1.0} | {r["score"] for r,_ in samples if r["score"] is not None})
    margins = sorted({0.0} | {r["margin"] for r,_ in samples if r["margin"] is not None})
    best = None
    for score in scores:
        for margin in margins:
            policy = {"min_score": score, "min_margin": margin, "min_passages": 2}
            predictions = [(decide(r,policy)["suggested_host"],label) for r,label in samples]
            false = sum(pred != "UNKNOWN" and pred != label for pred,label in predictions)
            correct = sum(pred != "UNKNOWN" and pred == label for pred,label in predictions)
            candidate = (correct, score, margin)
            if false == 0 and correct > 0 and (best is None or candidate > best):
                best = candidate
    if best is None:
        raise ValueError("Development data does not support any accepted name without a false name. Keep UNKNOWN and collect more development audio.")
    write_json(output, {"fingerprint": fingerprint, "enrollment_key": key, "min_score": best[1],
                        "min_margin": best[2], "min_passages": 2, "development_only": True,
                        "development_sources": sorted(sources), "development_cases": case_hashes,
                        "label_counts": counts, "accepted_development_clusters": best[0],
                        "limitation": "Small development samples can overfit. Thresholds are model-specific and remain unvalidated on held-out audio."})
