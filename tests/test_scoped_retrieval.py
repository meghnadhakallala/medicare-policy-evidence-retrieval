import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_scoped_retrieval import evidence_hit, fuse, required_chars


class ScopedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.required, self.spans = required_chars('before\nStage II or III\n\nApproved study\nafter\n',
                                                    '2,4', 'Stage II or III\n\nApproved study')
        self.chunks = [dict(document_id='target', source_spans=[[s['start'], s['end']]]) for s in self.spans]

    def test_split_evidence(self):
        self.assertTrue(evidence_hit(self.required, 'target', self.chunks))
        self.assertFalse(evidence_hit(self.required, 'target', self.chunks[:1]))

    def test_wrong_version_coordinates(self):
        self.chunks[1]['document_id'] = 'wrong-version'
        self.assertFalse(evidence_hit(self.required, 'target', self.chunks))

    def test_partial_quote(self):
        self.chunks[1]['source_spans'][0][1] -= 1
        self.assertFalse(evidence_hit(self.required, 'target', self.chunks))

    def test_locator_mismatch(self):
        with self.assertRaises(ValueError):
            required_chars('first\nsecond\n', '2', 'first')

    def test_rank_fusion_tie_break(self):
        self.assertEqual(fuse([3, 5], [5, 3], [3, 5]), [3, 5])
