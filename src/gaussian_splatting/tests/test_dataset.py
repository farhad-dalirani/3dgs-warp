import numpy as np
import torch

from gaussian_splatting.config import DatasetConfig
from gaussian_splatting.data.dataset import ColmapDataset


def make_dataset_with_ids(*image_ids: int) -> ColmapDataset:
    dataset = ColmapDataset.__new__(ColmapDataset)
    dataset.image_ids = image_ids
    return dataset


def test_dataset_config_rejects_invalid_test_fraction() -> None:
    for fraction in (-0.1, 1.0):
        try:
            DatasetConfig(root_dir=".", test_fraction=fraction)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected test_fraction={fraction} to fail")


def test_split_is_reproducible_disjoint_and_complete() -> None:
    dataset = make_dataset_with_ids(*range(1, 11))

    first = dataset._split_image_ids(test_fraction=0.2, split_seed=7)
    second = dataset._split_image_ids(test_fraction=0.2, split_seed=7)
    train_ids, test_ids = first

    assert first == second
    assert test_ids == (1, 6)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(train_ids) | set(test_ids) == set(dataset.image_ids)


def test_graphdeco_split_holds_out_every_eighth_filename() -> None:
    dataset = make_dataset_with_ids(*range(1, 19))
    dataset.images = {
        image_id: {"name": f"{19 - image_id:02d}.jpg"}
        for image_id in dataset.image_ids
    }  # type: ignore[assignment]

    train_ids, test_ids = dataset._split_image_ids(
        test_fraction=0.0,
        split_seed=7,
        split_strategy="graphdeco",
    )

    assert test_ids == (18, 10, 2)
    assert train_ids == (17, 16, 15, 14, 13, 12, 11, 9, 8, 7, 6, 5, 4, 3, 1)


def test_zero_test_fraction_assigns_every_view_to_training() -> None:
    dataset = make_dataset_with_ids(3, 8, 13)

    train_ids, test_ids = dataset._split_image_ids(
        test_fraction=0.0,
        split_seed=0,
    )

    assert train_ids == dataset.image_ids
    assert test_ids == ()


def test_training_view_sampling_uses_only_training_ids() -> None:
    dataset = make_dataset_with_ids(1, 2, 3, 4)
    dataset.train_image_ids = (1, 3)
    dataset.get_by_image_id = lambda image_id: image_id  # type: ignore[method-assign]
    generator = torch.Generator().manual_seed(4)

    sampled_ids = {dataset.sample_training_view(generator=generator) for _ in range(20)}

    assert sampled_ids <= set(dataset.train_image_ids)


def test_get_point_cloud_returns_aligned_sorted_float_tensors() -> None:
    dataset = make_dataset_with_ids()
    dataset.points3D = {
        8: {
            "xyz": np.array([8.0, 1.0, 2.0]),
            "rgb": np.array([255, 128, 0], dtype=np.uint8),
        },
        3: {
            "xyz": np.array([3.0, 4.0, 5.0]),
            "rgb": np.array([0, 64, 255], dtype=np.uint8),
        },
    }

    positions, colors = dataset.get_point_cloud()

    assert positions.dtype == torch.float32
    assert colors.dtype == torch.float32
    assert positions.device.type == "cpu"
    assert colors.device.type == "cpu"
    torch.testing.assert_close(
        positions,
        torch.tensor([[3.0, 4.0, 5.0], [8.0, 1.0, 2.0]]),
    )
    torch.testing.assert_close(
        colors,
        torch.tensor([[0.0, 64.0 / 255.0, 1.0], [1.0, 128.0 / 255.0, 0.0]]),
    )


def test_get_point_cloud_handles_empty_reconstruction() -> None:
    dataset = make_dataset_with_ids()
    dataset.points3D = {}

    positions, colors = dataset.get_point_cloud()

    assert positions.shape == (0, 3)
    assert colors.shape == (0, 3)
    assert positions.dtype == torch.float32
    assert colors.dtype == torch.float32
