"""Mosaic Ultralytics à quatre vues et recadrage pixel pour la détection."""

import random

from ultralytics.data.augment import LetterBox, Mosaic


class TrainMosaic(Mosaic):
    def get_indexes(self):
        # Tirage reproductible depuis le train entier, indépendant du cache des workers.
        return random.choices(range(len(self.dataset)), k=3)


class MosaicCrop:
    """Recadre le centre de la mosaïque. Sinon, garde le LetterBox de référence."""

    def __init__(self, size):
        self.size = size
        self.letterbox = LetterBox(new_shape=(size, size), scaleup=True)

    def __call__(self, labels):
        if "mosaic_border" not in labels:
            return self.letterbox(labels)
        image = labels["img"]
        height, width = image.shape[:2]
        top, left = (height - self.size) // 2, (width - self.size) // 2
        if min(top, left) < 0:
            raise ValueError("Toile Mosaic plus petite que la taille d’entrée.")
        labels["img"] = image[top:top + self.size, left:left + self.size].copy()
        labels["resized_shape"] = (self.size, self.size)
        # Le collate d’Ultralytics exige les mêmes clés dans les deux branches.
        labels["ratio_pad"] = None
        instances = labels["instances"]
        instances.convert_bbox("xyxy")
        instances.denormalize(width, height)
        instances.add_padding(-left, -top)
        instances.clip(self.size, self.size)
        labels["cls"] = labels["cls"][instances.remove_zero_area_boxes()]
        labels.pop("mosaic_border")
        return labels
