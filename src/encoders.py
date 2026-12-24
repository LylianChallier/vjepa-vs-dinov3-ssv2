"""Branches de lecture des encodeurs gelés : quels fichiers lire, et où se situe chaque token."""

from dataclasses import dataclass

import torch
from torch import Tensor

from src.config import Variant

NUM_FRAMES = 16
TUBELET = 2


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    files: dict[Variant, str]  # encodeurs par image : seulement "orig"
    offline: bool  # True : variantes calculées depuis "orig"

    def times(self, variant: Variant) -> Tensor:
        """Position de chaque token dans l'entrée, en frames : [T].

        Ce n'est pas l'instant d'origine : même valeur pour orig, reverse et shuffle.
        """
        step = 2 if variant == "stride" else 1
        frames = torch.arange(0, NUM_FRAMES, step, dtype=torch.float32)
        return frames if self.offline else frames.reshape(-1, TUBELET).mean(1)


ENCODERS: dict[str, EncoderSpec] = {
    spec.name: spec
    for spec in (
        EncoderSpec("dinov3", {"orig": "dinov3_frame"}, offline=True),
        EncoderSpec("dinov3_cls", {"orig": "dinov3_frame_cls"}, offline=True),
        EncoderSpec("vjepa_img", {"orig": "vjepa_img_frame"}, offline=True),
        EncoderSpec(
            "vjepa",
            {
                "orig": "vjepa_clip",
                "reverse": "vjepa_clip_rev",  # déjà en ordre inversé, ne pas retourner
                "shuffle": "vjepa_clip_shuf",
                "stride": "vjepa_clip_stride",
            },
            offline=False,
        ),
    )
}
