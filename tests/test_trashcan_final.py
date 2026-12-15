"""Small CPU checks for the locked TrashCan final evaluation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_trashcan_final import bootstrap, operational_matches
from prepare_trashcan_final import design


class FinalEvaluationTests(unittest.TestCase):
    def test_design_keeps_one_original_checkpoint_per_seed_in_p1(self):
        runs, contrasts = design([42, 43, 44])
        self.assertEqual((len(runs), len(contrasts)), (24, 13))
        self.assertEqual(len({r["checkpoint"] for r in runs}), 12)
        for seed in (42, 43, 44):
            group = [r for r in runs if r["protocol"]=="P1" and r["seed"]==seed]
            self.assertEqual(len(group), 5)
            self.assertEqual({r["checkpoint"] for r in group}, {f"original-s{seed}"})
        self.assertFalse(any(r["domain"]=="V3" and r["protocol"]=="P2" for r in runs))

    def test_operating_matching_is_one_to_one_and_prefers_correct_classes(self):
        target = [0,1]
        prediction = [1,0,0]
        ious = np.array([[.85,.64,.62],[.71,.74,.1]])
        chosen = operational_matches(target,prediction,ious,.5)
        self.assertEqual(set(chosen), {(0,1),(1,0)})
        self.assertEqual(operational_matches(target,prediction,ious,.9), [])

    def test_shared_bootstrap_leaves_identical_records_paired(self):
        plan = {
            "classes": ["debris"], "domains": {"original": [{"group":"a"},{"group":"b"}]},
            "evaluation": {"bootstrap_seed":42,"bootstrap_draws":12}
        }
        model = {"mAP50_95":.995,"records":[("a",[0],[0],[.9],[[True]*10]),
                                           ("b",[0],[0],[.8],[[True]*10])]}
        runs = [dict(model,key=k) for k in ("P1-original-s42","P1-V1-s42")]
        samples,summary=bootstrap(plan,runs)
        self.assertEqual(summary["groups"],2)
        self.assertEqual(samples[runs[0]["key"]],samples[runs[1]["key"]])
        self.assertEqual(summary["draws_without_class"],{"debris":0})


if __name__ == "__main__":
    unittest.main()
