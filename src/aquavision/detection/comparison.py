"""Mesures appariées du pilote, avec rééchantillonnage des séquences de validation."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou

from .training import TrashCanDataset


def historical_train_sample(rows, expected_digest):
    groups = defaultdict(list)
    for row in rows:
        if row["partition"] == "train":
            groups[row["group"]].append(row)
    rng = Random(42)
    selected = [row for group in sorted(groups)
                for row in rng.sample(sorted(groups[group], key=lambda item: item["id"]), min(4, len(groups[group])))]
    ids = "\n".join(row["id"] for row in selected) + "\n"
    if sha256(ids.encode()).hexdigest() != expected_digest:
        raise ValueError("L’échantillon train diffère de celui du diagnostic précédent.")
    return selected


def fixed_confusion(target, predicted, confidence, iou, classes, threshold, min_iou):
    """Apparie d’abord dans la même classe, puis compte les confusions restantes."""
    background = classes
    matrix = np.zeros((classes + 1, classes + 1), dtype=np.int64)
    keep = np.flatnonzero(confidence >= threshold)
    pairs = [(int(g), int(keep[p])) for g, p in np.argwhere(iou[:, keep] >= min_iou)]
    pairs.sort(key=lambda pair: (target[pair[0]] != predicted[pair[1]], -iou[pair]))
    matched_gt, matched_pred = set(), set()
    for g, p in pairs:
        if g not in matched_gt and p not in matched_pred:
            matrix[target[g], predicted[p]] += 1
            matched_gt.add(g)
            matched_pred.add(p)
    for g, category in enumerate(target):
        if g not in matched_gt:
            matrix[category, background] += 1
    for p in keep:
        if p not in matched_pred:
            matrix[background, predicted[p]] += 1
    return matrix


def operating_scores(matrix):
    true = np.diag(matrix)[:-1]
    fp = matrix[:, :-1].sum(axis=0) - true
    fn = matrix[:-1, :].sum(axis=1) - true
    tp, fp_total, fn_total = int(true.sum()), int(fp.sum()), int(fn.sum())
    return {"tp": tp, "fp": fp_total, "fn": fn_total,
            "precision_micro": tp / max(1, tp + fp_total), "recall_micro": tp / max(1, tp + fn_total),
            "by_class": [{"tp": int(t), "fp": int(p), "fn": int(n),
                          "precision": int(t) / max(1, int(t + p)), "recall": int(t) / max(1, int(t + n))}
                         for t, p, n in zip(true, fp, fn)]}


class ComparisonValidator(DetectionValidator):
    """Même géométrie et même AP native pour les deux checkpoints."""

    def __init__(self, *, rows, policy, example_ids=(), **kwargs):
        super().__init__(**kwargs)
        self.rows = {Path(row["path"]).name: row for row in rows}
        self.policy = policy
        self.records = []
        self.observed = set()
        self.matrix = None
        self.example_ids = set(example_ids)
        self.example_predictions = {}

    def init_metrics(self, model):
        super().init_metrics(model)
        self.matrix = np.zeros((self.nc + 1, self.nc + 1), dtype=np.int64)

    def build_dataset(self, img_path, mode="val", batch=None):
        return TrashCanDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch,
                               augment=False, hyp=self.args, rect=False, cache=False, stride=int(self.stride),
                               task="detect", data=self.data)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        # La version épinglée accumule un tableau TP [détections, 10 IoU] par image.
        native_tp = self.metrics.stats["tp"][-len(preds):]
        for index, (pred, tp) in enumerate(zip(preds, native_tp, strict=True)):
            target = self._prepare_batch(index, batch)
            row = self.rows[Path(target["im_file"]).name]
            if row["id"] in self.observed:
                raise ValueError("Image évaluée plusieurs fois.")
            self.observed.add(row["id"])
            gt = target["cls"].cpu().numpy().astype(int)
            labels = pred["cls"].cpu().numpy().astype(int)
            scores = pred["conf"].cpu().numpy()
            if len(gt) != row["objects"]:
                raise ValueError("Nombre de boîtes chargé différent du gel.")
            self.records.append((row["group"], gt, labels, scores, tp))
            iou = box_iou(target["bboxes"], pred["bboxes"]).cpu().numpy()
            self.matrix += fixed_confusion(gt, labels, scores, iou, self.nc,
                                           self.policy["operating_confidence"], self.policy["matching_iou"])
            if row["id"] in self.example_ids:
                native = self.scale_preds(pred, target)["bboxes"].cpu().numpy()
                self.example_predictions[row["id"]] = [
                    {"class": self.names[int(category)], "xyxy": box.tolist(), "confidence": float(score)}
                    for category, box, score in zip(labels, native, scores)
                    if score >= self.policy["operating_confidence"]
                ]


def ap_inputs(records, groups, class_count):
    """Trie une fois les détections. Le bootstrap conserve cet ordre en cas d’égalité."""
    group_id = {name: index for index, name in enumerate(groups)}
    objects = np.zeros((class_count, len(groups)), dtype=np.int64)
    pred = []
    for group, gt, labels, scores, hits in records:
        np.add.at(objects[:, group_id[group]], gt, 1)
        pred.append((labels, scores, hits, np.full(len(labels), group_id[group], dtype=int)))
    labels, scores, hits, ids = [np.concatenate(items) for items in zip(*pred)]
    order = np.argsort(-scores)
    by_class = [(hits[order[labels[order] == category]], ids[order[labels[order] == category]])
                for category in range(class_count)]
    return objects, by_class


def map_at_weights(inputs, weights):
    """Rejoue l’AP Ultralytics après duplication des groupes tirés avec remise."""
    objects, by_class = inputs
    counts = objects @ weights
    values = []
    recall_grid = np.linspace(0.0, 1.0, 101)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for count, (hits, group_ids) in zip(counts, by_class):
        if not count:
            continue
        repeated = np.repeat(hits, weights[group_ids], axis=0)
        if not len(repeated):
            values.append(0.0)
            continue
        tp = np.cumsum(repeated, axis=0)
        recall = tp / (count + 1e-16)
        precision = tp / np.arange(1, len(tp) + 1)[:, None]
        recall = np.vstack((np.zeros(10), recall, np.ones(10)))
        precision = np.vstack((np.ones(10), precision, np.zeros(10)))
        envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
        values.append(np.mean([integrate(np.interp(recall_grid, recall[:, k], envelope[:, k]), recall_grid)
                               for k in range(10)]))
    return float(np.mean(values)) if values else None


def paired_bootstrap(reference, pilot, groups, class_count, draws, seed):
    before = ap_inputs(reference, groups, class_count)
    after = ap_inputs(pilot, groups, class_count)
    if not np.array_equal(before[0], after[0]):
        raise ValueError("Les annotations doivent être identiques pour les deux checkpoints.")
    rng = np.random.default_rng(seed)
    differences = []
    missing = np.zeros(class_count, dtype=int)
    for index in range(draws):
        weights = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        missing += (before[0] @ weights == 0)
        a, b = map_at_weights(before, weights), map_at_weights(after, weights)
        if a is not None and b is not None:
            differences.append(b - a)
        if (index + 1) % 500 == 0:
            print(f"Bootstrap validation : {index + 1}/{draws}", flush=True)
    if not differences:
        raise ValueError("Aucun tirage bootstrap exploitable.")
    return {"draws": draws, "valid_draws": len(differences), "groups": len(groups),
            "ci95": np.quantile(differences, (0.025, 0.975)).tolist(),
            "draws_without_class": missing.tolist(), "deltas": differences}
