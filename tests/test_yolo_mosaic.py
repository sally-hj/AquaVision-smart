from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

import numpy as np

try:
    pinned = version("ultralytics") == "8.3.228"
except PackageNotFoundError:
    pinned = False
if not pinned:
    raise SkipTest("Les tests Mosaic requièrent Ultralytics 8.3.228.")

from ultralytics.data.augment import LetterBox, RandomFlip
from ultralytics.utils.instance import Instances

from aquavision.detection.comparison import fixed_confusion, operating_scores, paired_bootstrap
from aquavision.detection.mosaic import MosaicCrop, TrainMosaic
from aquavision.detection.training import TrashCanDataset


class ToyTiles:
    imgsz = 640
    cache = None
    rect = False

    def __init__(self, empty=False):
        self.augment = True
        sources = [
            ([[300, 400, 370, 480], [20, 20, 30, 30]], [1, 9]),
            ([[10, 460, 50, 500]], [2]),
            ([], []),
            ([[10, 20, 90, 160]], [3]),
        ]
        self.records = []
        for index, (coords, classes) in enumerate(sources):
            if empty:
                coords, classes = [], []
            boxes = np.asarray(coords, dtype=np.float32).reshape(-1, 4)
            self.records.append({
                "img": np.full((640, 640, 3), 20 + index * 40, np.uint8),
                "ori_shape": (640, 640), "resized_shape": (640, 640), "im_file": str(index),
                "ratio_pad": (1.0, 1.0), "cls": np.asarray(classes, np.float32).reshape(-1, 1),
                "instances": Instances(boxes, segments=np.empty((0, 0, 2), np.float32), bbox_format="xyxy", normalized=False),
            })

    def __len__(self):
        return len(self.records)

    def get_image_and_label(self, index):
        return deepcopy(self.records[index])


class MosaicPipelineTest(TestCase):
    def setUp(self):
        self.hyp = SimpleNamespace(mosaic=0.5, fliplr=0.0)

    def test_mosaic_probability_and_junction_in_mixed_batch(self):
        dataset = ToyTiles()
        transforms = TrashCanDataset.build_transforms(dataset, self.hyp)
        self.assertIsInstance(transforms.transforms[0], TrainMosaic)
        self.assertEqual(transforms.transforms[0].p, 0.5)
        self.assertIsInstance(transforms.transforms[1], MosaicCrop)
        self.assertIsInstance(transforms.transforms[2], RandomFlip)
        with patch("aquavision.detection.mosaic.random.choices", return_value=[1, 2, 3]), patch(
            "ultralytics.data.augment.random.uniform", side_effect=[0.25, 640, 640, 0.9, 0.75, 0.9]
        ):
            mosaic = transforms(dataset.get_image_and_label(0))
            base = transforms(dataset.get_image_and_label(0))
        self.assertIsNone(mosaic["ratio_pad"])
        self.assertIsNotNone(base["ratio_pad"])
        self.assertEqual(set(mosaic), set(base))
        self.assertEqual(tuple(mosaic["img"].shape), (3, 640, 640))
        np.testing.assert_equal(mosaic["cls"].numpy().ravel(), [1, 2, 3])
        expected = np.array([[25, 120, 50, 80], [350, 160, 40, 40], [370, 410, 80, 140]]) / 640
        np.testing.assert_allclose(mosaic["bboxes"].numpy(), expected, atol=1e-6)
        self.assertEqual(int(mosaic["img"][0, 500, 500]), 140)
        batch = TrashCanDataset.collate_fn([mosaic, base])
        self.assertEqual(tuple(batch["img"].shape), (2, 3, 640, 640))
        self.assertEqual(len(batch["cls"]), 5)

    def test_empty_mosaic_and_non_training_dataset(self):
        dataset = ToyTiles(empty=True)
        with patch("aquavision.detection.mosaic.random.choices", return_value=[1, 2, 3]), patch(
            "ultralytics.data.augment.random.uniform", side_effect=[0.25, 640, 640, 0.9]
        ):
            sample = TrashCanDataset.build_transforms(dataset, self.hyp)(dataset.get_image_and_label(0))
        self.assertEqual(tuple(sample["bboxes"].shape), (0, 4))
        self.assertEqual(tuple(sample["cls"].shape), (0, 1))
        self.assertEqual(tuple(sample["img"].shape), (3, 640, 640))
        for split in ("val", "test"):
            with self.subTest(split=split):
                dataset.augment = False
                transforms = TrashCanDataset.build_transforms(dataset, self.hyp)
                self.assertIsInstance(transforms.transforms[0], LetterBox)
                self.assertEqual(len(transforms.transforms), 2)
                sample = transforms(dataset.get_image_and_label(0))
                self.assertIsNotNone(sample["ratio_pad"])


class ComparisonTest(TestCase):
    def test_confusions_at_fixed_operating_point(self):
        actual = fixed_confusion(np.array([0, 1]), np.array([0, 0, 1]), np.array([0.9, 0.3, 0.2]),
                                 np.array([[.9, 0, 0], [0, .8, .9]]), 2, .25, .5)
        scores = operating_scores(actual)
        self.assertEqual((scores["tp"], scores["fp"], scores["fn"]), (1, 1, 1))
        self.assertEqual(scores["recall_micro"], 0.5)

    def test_paired_bootstrap_identical_and_improved_checkpoints(self):
        hits = np.ones((1, 10), dtype=bool)
        before = [(group, np.array([0]), np.array([0]), np.array([.9]), ~hits) for group in ("a", "b")]
        after = [(group, np.array([0]), np.array([0]), np.array([.9]), hits) for group in ("a", "b")]
        same = paired_bootstrap(before, before, ["a", "b"], 1, 20, 42)
        better = paired_bootstrap(before, after, ["a", "b"], 1, 20, 42)
        self.assertEqual(same["ci95"], [0, 0])
        self.assertGreater(better["ci95"][0], .9)
