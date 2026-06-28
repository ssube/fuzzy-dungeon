"""The channel stack: canonical text-then-image order, feature shapes, ablation toggling."""

import numpy as np

from dungeon.components import ConveyorGene, LensGene
from dungeon.conveyor.lens import TextLens, VisionLens
from dungeon.evolve.channels import Observation, StackSpec, build_features, stack_spec

_GENE = ConveyorGene(emphasis=(1.0, 1.0, 1.0), radius=8, max_entities=4)
_LENS = LensGene(modality="colormap", blur=0.0, mask=0.0, bit_depth=256, crop=7)


def test_stack_spec_orders_text_before_image() -> None:
    lenses = [
        TextLens("t0", _GENE, modality="text"),
        VisionLens("v0", _LENS),
        TextLens("t1", _GENE, modality="prose"),
    ]
    spec = stack_spec(lenses)
    assert spec.text_names == ["t0", "t1"]
    assert list(spec.image_specs) == ["v0"]
    assert spec.channel_names == ["t0", "t1", "v0"]


def test_build_features_shapes() -> None:
    spec = StackSpec(text_names=["a", "b"], image_specs={"img": 3})
    obs = Observation(
        text={"a": "monster east near", "b": "treasure west"},
        images={"img": np.zeros((5, 5, 3), dtype=np.float32)},
    )
    text_feats, image_layers = build_features(obs, spec, dim=16)
    assert text_feats.shape == (2, 16)
    assert image_layers["img"].shape == (3, 5, 5)  # transposed to [C, H, W]
    assert image_layers["img"].dtype.is_floating_point


def test_build_features_casts_integer_image_layers_to_float() -> None:
    spec = StackSpec(text_names=[], image_specs={"idx": 1})
    obs = Observation(images={"idx": np.zeros((5, 5, 1), dtype=np.int64)})
    _, image_layers = build_features(obs, spec, dim=16)
    assert image_layers["idx"].shape == (1, 5, 5)
    assert image_layers["idx"].dtype.is_floating_point


def test_ablation_toggling_changes_channel_count() -> None:
    full = [TextLens("t0", _GENE, modality="text"), VisionLens("v0", _LENS)]
    text_only = [lens for lens in full if lens.modality in {"text"}]
    assert len(stack_spec(full).channel_names) == 2
    assert len(stack_spec(text_only).channel_names) == 1
    assert stack_spec(text_only).image_specs == {}
