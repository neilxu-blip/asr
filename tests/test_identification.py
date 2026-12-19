import json
from pathlib import Path
import tempfile
import unittest

from volley_bench.identity_data import choose_passages
from volley_bench.audio import sha256
from volley_bench.identification import audit
from volley_bench.identity_match import decide, enrollment_key, freeze, load_policy, rank_clusters


def bank_fixture():
    records = [{"kind": "enrollment", "host": host, "sha256": host, "embedding": vector}
               for host,vector in zip(("Host A","Host B","Host C"), ([1,0,0],[0,1,0],[0,0,1]))]
    for speaker in ("S0","S1"):
        records.extend({"kind":"probe","speaker_id":speaker,"embedding":[1,0,0]} for _ in range(2))
    return {"fingerprint":{"model":"unit-test-only", "backend":"cpu", "dimension":3},"records":records}


class IdentificationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {"timeline":[{"speaker_id":"S0"},{"speaker_id":"S1"}],
                        "audio":{"source_sha256":"held-out"}}
        self.policy = {"min_score":0.6,"min_margin":0.1,"min_passages":2}

    def test_all_three_candidates_for_two_clusters_without_unique_assignment(self):
        ranks = rank_clusters(self.dataset, bank_fixture())
        for rank in ranks.values():
            self.assertEqual(set(rank["scores"]), {"Host A","Host B","Host C"})
            self.assertEqual(decide(rank,self.policy)["suggested_host"], "Host A")

    def test_no_policy_withholds_clear_nearest_match(self):
        rank = rank_clusters(self.dataset, bank_fixture())["S0"]
        result = decide(rank,None)
        self.assertEqual(result["suggested_host"], "UNKNOWN")
        self.assertEqual(result["unknown_reason"], "no_frozen_development_policy")

    def test_weak_and_ambiguous_clusters_never_receive_leftover_host(self):
        bank = bank_fixture()
        for record in bank["records"]:
            if record.get("speaker_id") == "S1":
                record["embedding"] = [0.7,0.7,0]
        ranks = rank_clusters(self.dataset, bank)
        self.assertEqual(decide(ranks["S0"],self.policy)["suggested_host"], "Host A")
        result = decide(ranks["S1"],self.policy)
        self.assertEqual(result["suggested_host"], "UNKNOWN")
        self.assertEqual(result["unknown_reason"], "ambiguous_top_two")
        ranks["S1"]["score"] = 0.1
        self.assertEqual(decide(ranks["S1"],self.policy)["unknown_reason"], "weak_similarity")

    def test_missing_third_enrollment_does_not_narrow_candidate_set(self):
        bank = bank_fixture()
        bank["records"] = [r for r in bank["records"] if r.get("host") != "Host C"]
        rank = rank_clusters(self.dataset,bank)["S0"]
        self.assertIn("Host C",rank["scores"])
        self.assertEqual(decide(rank,self.policy)["suggested_host"], "UNKNOWN")

    def test_policy_rejects_another_model_or_development_source(self):
        bank = bank_fixture()
        policy = dict(self.policy, fingerprint=bank["fingerprint"], enrollment_key=enrollment_key(bank),
                      development_only=True, development_sources=["held-out"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"policy.json"
            path.write_text(json.dumps(policy))
            with self.assertRaisesRegex(ValueError,"Held-out"):
                load_policy(path,self.dataset,bank)
            policy["development_sources"] = ["development"]
            policy["fingerprint"] = {"model":"different-model"}
            path.write_text(json.dumps(policy))
            with self.assertRaisesRegex(ValueError,"another model"):
                load_policy(path,self.dataset,bank)

    def test_selected_passages_exclude_overlaps_and_stay_disjoint(self):
        timeline = [{"start":0,"end":50,"speaker_id":"A"},
                    {"start":10,"end":20,"speaker_id":"B"},
                    {"start":60,"end":90,"speaker_id":"B"}]
        selected = choose_passages(timeline)
        self.assertGreaterEqual(sum(p["speaker_id"]=="A" for p in selected),2)
        for p in selected:
            self.assertAlmostEqual(p["end"]-p["start"],6)
            for other in timeline:
                if p["speaker_id"] != other["speaker_id"]:
                    self.assertFalse(p["start"] < other["end"] and p["end"] > other["start"])
        for index,p in enumerate(selected):
            for q in selected[index+1:]:
                self.assertFalse(p["start"] < q["end"] and p["end"] > q["start"])

    def test_calibration_refuses_evaluation_audio_and_inadequate_development(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = dict(self.dataset, role="evaluation", enrollment_sources=[])
            (root/"dataset.json").write_text(json.dumps(dataset))
            bank = bank_fixture()
            bank["dataset_sha256"] = sha256(root/"dataset.json")
            (root/"bank.json").write_text(json.dumps(bank))
            cases = {"cases":[{"dataset":"dataset.json","embeddings":"bank.json","labels":{"S0":"Host A"}}]}
            (root/"cases.json").write_text(json.dumps(cases))
            with self.assertRaisesRegex(ValueError,"development datasets"):
                freeze(root/"cases.json",root/"policy.json")
            dataset["role"] = "development"
            (root/"dataset.json").write_text(json.dumps(dataset))
            bank["dataset_sha256"] = sha256(root/"dataset.json")
            (root/"bank.json").write_text(json.dumps(bank))
            with self.assertRaisesRegex(ValueError,"Insufficient development"):
                freeze(root/"cases.json",root/"policy.json")
            self.assertFalse((root/"policy.json").exists())

    def test_missing_enrollment_is_not_a_zero_error_absence_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            review = {"dataset_sha256":"test-fixture", "models":{"wespeaker":{"status":"pending three-host enrollment"}},"rows":[]}
            labels = {"dataset_sha256":"test-fixture", "human_verified":True,"absent_host":"Host C"}
            (root/"review.json").write_text(json.dumps(review))
            (root/"labels.json").write_text(json.dumps(labels))
            audit(root/"review.json",root/"labels.json",root/"audit.json")
            result = json.loads((root/"audit.json").read_text())["models"]["wespeaker"]
            self.assertIn("not run",result["status"])
            self.assertNotIn("incorrect_seconds",result)


if __name__ == "__main__":
    unittest.main()
