import unittest

from volley_bench.compare import align_words


class WordAttributionTests(unittest.TestCase):
    def word(self, start=1, end=2):
        return [{"start": start, "end": end, "text": "yes"}]

    def test_simultaneous_speakers_are_preserved(self):
        timeline = [{"start": 0, "end": 3, "speaker_id": "A"},
                    {"start": 1.5, "end": 2.5, "speaker_id": "B"}]
        result = align_words(self.word(), timeline)[0]
        self.assertEqual(result["speaker_id"], "A")
        self.assertEqual(result["candidates"], {"A": 1, "B": 0.5})
        self.assertTrue(result["overlap"])
        self.assertTrue(result["ambiguous"])
        self.assertEqual(len(timeline), 2)

    def test_boundary_tie_is_ambiguous_without_simultaneous_speech(self):
        timeline = [{"start": 0, "end": 1.5, "speaker_id": "A"},
                    {"start": 1.5, "end": 3, "speaker_id": "B"}]
        result = align_words(self.word(), timeline)[0]
        self.assertIsNone(result["speaker_id"])
        self.assertTrue(result["ambiguous"])
        self.assertFalse(result["overlap"])

    def test_duplicate_tracks_cannot_inflate_one_speaker(self):
        timeline = [{"start": 1, "end": 1.6, "speaker_id": "A"}]*2
        timeline += [{"start": 1.2, "end": 2, "speaker_id": "B"}]
        result = align_words(self.word(), timeline)[0]
        self.assertEqual(result["speaker_id"], "B")
        self.assertAlmostEqual(result["candidates"]["A"], 0.6)

    def test_gap_and_zero_duration_are_flagged(self):
        gap = align_words(self.word(), [])[0]
        self.assertIsNone(gap["speaker_id"])
        self.assertTrue(gap["unassigned"])
        self.assertTrue(gap["ambiguous"])
        point = align_words(self.word(1, 1), [{"start": 0, "end": 2, "speaker_id": "A"}])[0]
        self.assertEqual(point["speaker_id"], "A")
        self.assertTrue(point["ambiguous"])


if __name__ == "__main__":
    unittest.main()
