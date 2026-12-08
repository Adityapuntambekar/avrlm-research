"""SemanticPOSS = KittiFormatDataset with configs/remap_semposs.yaml (docs/v2/SPEC.md A2)."""
import os
from .kitti_format import KittiFormatDataset

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "remap_semposs.yaml")


def SemanticPOSS(root, split="train", **kw):
    return KittiFormatDataset(root, CONFIG, split=split, **kw)
