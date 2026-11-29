import pytest
import torch

from gaussian_splatting.data import Camera
from gaussian_splatting.model.covariance import build_covariance_from_parameters
from gaussian_splatting.renderer.footprints import (
    invert_covariances_2d,
    largest_eigenvalues_2d,
    splat_bounding_boxes,
    three_sigma_splat_radii_2d,
)
from gaussian_splatting.renderer.projections import (
    ProjectSelectedGaussians,
    ProjectWorldCovariances,
    project_cached_covariances_cuda,
    project_gaussian_covariances_camera_to_pixels,
    project_gaussian_covariances_world_to_pixels,
    project_gaussian_means_camera_to_pixels,
    project_gaussian_means_world_to_pixels,
    transform_gaussian_covariances_world_to_camera,
    transform_gaussian_means_world_to_camera,
)
from gaussian_splatting.renderer.tiling import (
    build_tile_keys_cuda,
    gaussian_indices_by_tile,
    prepare_splat_tile_coverage,
    splat_tile_coordinates,
    tile_gaussian_pairs,
    tile_gaussian_pairs_from_coordinates,
)


def test_invert_covariances_2d_returns_packed_conic_coefficients() -> None:
    covariances = torch.tensor(
        [
            [[4.0, 1.0], [1.0, 3.0]],
            [[2.0, -0.5], [-0.5, 1.0]],
        ]
    )

    conics = invert_covariances_2d(covariances)

    inverse = torch.linalg.inv(covariances)
    expected = torch.stack(
        (inverse[:, 0, 0], inverse[:, 0, 1], inverse[:, 1, 1]),
        dim=1,
    )
    torch.testing.assert_close(conics, expected)


def test_invert_covariances_2d_rejects_singular_covariance() -> None:
    with pytest.raises(ValueError, match="finite and nonzero"):
        invert_covariances_2d(torch.tensor([[[1.0, 1.0], [1.0, 1.0]]]))


def test_invert_covariances_2d_rejects_non_floating_input() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        invert_covariances_2d(torch.ones((1, 2, 2), dtype=torch.int64))


def test_largest_eigenvalues_2d_returns_largest_value_for_each_covariance() -> None:
    covariances_px = torch.tensor(
        [
            [[4.0, 0.0], [0.0, 1.0]],
            [[2.0, 1.0], [1.0, 2.0]],
        ]
    )

    eigenvalues = largest_eigenvalues_2d(covariances_px)

    torch.testing.assert_close(eigenvalues, torch.tensor([4.0, 3.0]))


def test_largest_eigenvalues_2d_accepts_single_covariance() -> None:
    eigenvalue = largest_eigenvalues_2d(torch.diag(torch.tensor([2.0, 5.0])))

    torch.testing.assert_close(eigenvalue, torch.tensor(5.0))


def test_largest_eigenvalues_2d_matches_symmetric_eigendecomposition() -> None:
    generator = torch.Generator().manual_seed(7)
    matrices = torch.randn((128, 2, 2), generator=generator)
    covariances = matrices @ matrices.mT

    eigenvalues = largest_eigenvalues_2d(covariances)

    expected = torch.linalg.eigvalsh(covariances)[..., -1]
    torch.testing.assert_close(eigenvalues, expected)


@pytest.mark.parametrize(
    "covariances_px",
    [torch.ones(2), torch.ones((2, 3)), torch.ones((1, 3, 3))],
)
def test_largest_eigenvalues_2d_rejects_invalid_shapes(
    covariances_px: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match=r"shape \(\.\.\., 2, 2\)"):
        largest_eigenvalues_2d(covariances_px)


def test_three_sigma_splat_radii_2d_returns_rounded_up_radii() -> None:
    radii = three_sigma_splat_radii_2d(torch.tensor([1.0, 2.0, 4.0]))

    torch.testing.assert_close(radii, torch.tensor([3.0, 5.0, 6.0]))


@pytest.mark.parametrize("largest_eigenvalue", [torch.tensor(1.0), torch.ones((2, 1))])
def test_three_sigma_splat_radii_2d_rejects_invalid_shapes(
    largest_eigenvalue: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match=r"shape \(N,\)"):
        three_sigma_splat_radii_2d(largest_eigenvalue)


def test_splat_bounding_boxes_returns_four_corners() -> None:
    means_px = torch.tensor([[10.0, 20.0], [0.0, 5.0]])
    splat_radii = torch.tensor([2.0, 1.0])

    corners = splat_bounding_boxes(means_px, splat_radii)

    expected = torch.tensor(
        [
            [[8.0, 18.0], [12.0, 18.0], [8.0, 22.0], [12.0, 22.0]],
            [[-1.0, 4.0], [1.0, 4.0], [-1.0, 6.0], [1.0, 6.0]],
        ]
    )
    torch.testing.assert_close(corners, expected)


@pytest.mark.parametrize(
    ("means_px", "splat_radii", "message"),
    [
        (torch.ones(2), torch.ones(1), "means_px shape"),
        (torch.ones((1, 2)), torch.ones((1, 1)), "splat_radii shape"),
        (torch.ones((2, 2)), torch.ones(1), "same batch size"),
    ],
)
def test_splat_bounding_boxes_rejects_invalid_shapes(
    means_px: torch.Tensor,
    splat_radii: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        splat_bounding_boxes(means_px, splat_radii)


def test_splat_bounding_boxes_rejects_mismatched_dtypes() -> None:
    with pytest.raises(ValueError, match="same device and dtype"):
        splat_bounding_boxes(
            torch.ones((1, 2), dtype=torch.float32),
            torch.ones(1, dtype=torch.float64),
        )


def test_splat_tile_coordinates_supports_variable_and_empty_coverage() -> None:
    bounding_boxes = torch.tensor(
        [
            [[1.0, 1.0], [20.0, 1.0], [1.0, 10.0], [20.0, 10.0]],
            [[40.0, 0.0], [50.0, 0.0], [40.0, 10.0], [50.0, 10.0]],
            [[-20.0, 0.0], [-1.0, 0.0], [-20.0, 10.0], [-1.0, 10.0]],
        ]
    )

    covered_tiles = splat_tile_coordinates(
        bounding_boxes,
        image_width=32,
        image_height=32,
        tile_size=16,
    )

    torch.testing.assert_close(covered_tiles.counts, torch.tensor([2, 0, 0]))
    torch.testing.assert_close(
        covered_tiles.coordinates[covered_tiles.splat_indices == 0],
        torch.tensor([[0, 0], [1, 0]]),
    )
    assert covered_tiles.coordinates[covered_tiles.splat_indices == 1].shape == (0, 2)
    assert covered_tiles.coordinates[covered_tiles.splat_indices == 2].shape == (0, 2)


def test_tile_coverage_skips_invalid_splats_without_renumbering() -> None:
    _, _, coverage = prepare_splat_tile_coverage(
        means_px=torch.tensor([[8.0, 8.0], [8.0, 8.0], [24.0, 8.0]]),
        largest_eigenvalues=torch.tensor([1.0, float("nan"), 1.0]),
        image_width=32,
        image_height=16,
        valid_splats=torch.tensor([True, False, True]),
    )

    torch.testing.assert_close(coverage.counts, torch.tensor([1, 0, 1]))
    torch.testing.assert_close(coverage.splat_indices, torch.tensor([0, 2]))
    torch.testing.assert_close(coverage.coordinates, torch.tensor([[0, 0], [1, 0]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_direct_tile_keys_match_pytorch_overlap_order() -> None:
    means = torch.tensor(
        [[15.0, 15.0], [15.0, 15.0], [-3.0, 12.0], [99.0, 2.0], [8.0, 8.0]],
        device="cuda",
    )
    eigenvalues = torch.tensor([1.0, 1.0, 1.0, 1.0, float("nan")], device="cuda")
    depths = torch.tensor([2.0, 2.0, 1.0, 3.0, 1.0], device="cuda")
    valid = torch.tensor([True, True, True, True, False], device="cuda")
    radii, _, coverage = prepare_splat_tile_coverage(
        means, eigenvalues, 31, 23, valid_splats=valid
    )
    x, y = coverage.coordinates.unbind(dim=1)
    expected_keys = ((y * 2 + x) << 32) | depths[coverage.splat_indices].view(
        torch.int32
    ).long()

    keys, rows = build_tile_keys_cuda(means, radii, depths, valid, 2, 2, 16)

    torch.testing.assert_close(keys, expected_keys)
    torch.testing.assert_close(rows, coverage.splat_indices)


def test_splat_tile_coordinates_clips_coverage_to_image_tiles() -> None:
    bounding_boxes = torch.tensor(
        [[[-5.0, -5.0], [20.0, -5.0], [-5.0, 20.0], [20.0, 20.0]]]
    )

    covered_tiles = splat_tile_coordinates(
        bounding_boxes,
        image_width=32,
        image_height=32,
        tile_size=16,
    )

    torch.testing.assert_close(
        covered_tiles.coordinates[covered_tiles.splat_indices == 0],
        torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]),
    )


def test_splat_tile_coordinates_rejects_invalid_box_shape() -> None:
    with pytest.raises(ValueError, match="bounding_boxes shape"):
        splat_tile_coordinates(torch.ones((2, 2)), 32, 32)


@pytest.mark.parametrize(
    ("image_width", "image_height", "tile_size", "message"),
    [
        (0, 32, 16, "image_width"),
        (32, -1, 16, "image_height"),
        (32, 32, 0, "tile_size"),
    ],
)
def test_splat_tile_coordinates_rejects_non_positive_sizes(
    image_width: int,
    image_height: int,
    tile_size: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        splat_tile_coordinates(
            torch.ones((1, 4, 2)), image_width, image_height, tile_size
        )


def test_gaussian_indices_by_tile_uses_row_major_linear_tile_ids() -> None:
    indices_by_tile = gaussian_indices_by_tile(
        gaussian_indices=torch.tensor([5, 9, 12]),
        tile_coordinates_by_splat=[
            torch.tensor([[0, 0], [1, 0]]),
            torch.empty((0, 2), dtype=torch.int64),
            torch.tensor([[1, 0], [2, 1]]),
        ],
        tile_count_x=3,
        tile_count_y=2,
    )

    assert len(indices_by_tile) == 6
    torch.testing.assert_close(indices_by_tile[0], torch.tensor([5]))
    torch.testing.assert_close(indices_by_tile[1], torch.tensor([5, 12]))
    assert indices_by_tile[2].shape == (0,)
    assert indices_by_tile[3].shape == (0,)
    assert indices_by_tile[4].shape == (0,)
    torch.testing.assert_close(indices_by_tile[5], torch.tensor([12]))


def test_gaussian_indices_by_tile_rejects_out_of_bounds_coordinates() -> None:
    with pytest.raises(ValueError, match="outside the tile grid"):
        gaussian_indices_by_tile(
            gaussian_indices=torch.tensor([4]),
            tile_coordinates_by_splat=[torch.tensor([[2, 0]])],
            tile_count_x=2,
            tile_count_y=2,
        )


def test_gaussian_indices_by_tile_rejects_mismatched_batch_size() -> None:
    with pytest.raises(ValueError, match="same batch size"):
        gaussian_indices_by_tile(
            gaussian_indices=torch.tensor([4, 7]),
            tile_coordinates_by_splat=[torch.tensor([[0, 0]])],
            tile_count_x=2,
            tile_count_y=2,
        )


def test_tile_gaussian_pairs_from_coordinates_vectorizes_overlap_pairs() -> None:
    pairs = tile_gaussian_pairs_from_coordinates(
        gaussian_indices=torch.tensor([5, 9, 12]),
        tile_coordinates_by_splat=[
            torch.tensor([[0, 0], [1, 0]]),
            torch.empty((0, 2), dtype=torch.int64),
            torch.tensor([[1, 0], [2, 1]]),
        ],
        tile_count_x=3,
        tile_count_y=2,
    )

    torch.testing.assert_close(
        pairs,
        torch.tensor([[0, 5], [1, 5], [1, 12], [5, 12]]),
    )


def test_tile_gaussian_pairs_from_coordinates_handles_no_gaussians() -> None:
    pairs = tile_gaussian_pairs_from_coordinates(
        gaussian_indices=torch.empty((0,), dtype=torch.int64),
        tile_coordinates_by_splat=[],
        tile_count_x=3,
        tile_count_y=2,
    )

    assert pairs.shape == (0, 2)


def test_tile_gaussian_pairs_flattens_indices_in_tile_order() -> None:
    pairs = tile_gaussian_pairs(
        [
            torch.tensor([5]),
            torch.tensor([5, 12]),
            torch.empty((0,), dtype=torch.int64),
            torch.tensor([9]),
        ]
    )

    torch.testing.assert_close(
        pairs,
        torch.tensor([[0, 5], [1, 5], [1, 12], [3, 9]]),
    )


def test_tile_gaussian_pairs_handles_no_overlaps() -> None:
    pairs = tile_gaussian_pairs(
        [
            torch.empty((0,), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64),
        ]
    )

    assert pairs.shape == (0, 2)
    assert pairs.dtype == torch.int64


def test_prepare_splat_tile_coverage_composes_coverage_stages() -> None:
    radii, bounding_boxes, covered_tiles = prepare_splat_tile_coverage(
        means_px=torch.tensor([[8.0, 8.0], [20.0, 8.0]]),
        largest_eigenvalues=torch.tensor([1.0, 4.0]),
        image_width=32,
        image_height=32,
        tile_size=16,
    )

    torch.testing.assert_close(radii, torch.tensor([3.0, 6.0]))
    torch.testing.assert_close(
        bounding_boxes,
        torch.tensor(
            [
                [[5.0, 5.0], [11.0, 5.0], [5.0, 11.0], [11.0, 11.0]],
                [[14.0, 2.0], [26.0, 2.0], [14.0, 14.0], [26.0, 14.0]],
            ]
        ),
    )
    torch.testing.assert_close(
        covered_tiles.coordinates[covered_tiles.splat_indices == 0],
        torch.tensor([[0, 0]]),
    )
    torch.testing.assert_close(
        covered_tiles.coordinates[covered_tiles.splat_indices == 1],
        torch.tensor([[0, 0], [1, 0]]),
    )


def make_camera() -> Camera:
    return Camera(
        width=640,
        height=480,
        fx=100.0,
        fy=200.0,
        cx=10.0,
        cy=20.0,
        rotation=torch.eye(3),
        translation=torch.tensor([1.0, -2.0, 3.0]),
    )


def test_transforms_and_projects_gaussian_means_in_two_stages() -> None:
    means_w = torch.tensor([[0.0, 0.0, 2.0], [-1.0, 2.0, 1.0]])
    camera = make_camera()

    means_c = transform_gaussian_means_world_to_camera(means_w, camera)
    means_px, depths_c = project_gaussian_means_camera_to_pixels(means_c, camera)

    torch.testing.assert_close(
        means_c,
        torch.tensor([[1.0, -2.0, 5.0], [0.0, 0.0, 4.0]]),
    )
    torch.testing.assert_close(means_px, torch.tensor([[30.0, -60.0], [10.0, 20.0]]))
    torch.testing.assert_close(depths_c, torch.tensor([5.0, 4.0]))


def test_project_gaussian_means_combines_both_projection_stages() -> None:
    means_w = torch.tensor([[0.0, 0.0, 2.0], [-1.0, 2.0, 1.0]])
    camera = make_camera()

    means_c, means_px, depths_c = project_gaussian_means_world_to_pixels(
        means_w, camera
    )

    expected_means_c = transform_gaussian_means_world_to_camera(means_w, camera)
    expected_means_px, expected_depths_c = project_gaussian_means_camera_to_pixels(
        expected_means_c,
        camera,
    )
    torch.testing.assert_close(means_c, expected_means_c)
    torch.testing.assert_close(means_px, expected_means_px)
    torch.testing.assert_close(depths_c, expected_depths_c)


def test_project_gaussian_means_is_differentiable() -> None:
    means_w = torch.tensor(
        [[0.0, 0.0, 2.0], [-1.0, 2.0, 1.0]],
        requires_grad=True,
    )

    means_c, means_px, depths_c = project_gaussian_means_world_to_pixels(
        means_w, make_camera()
    )
    (
        means_c.square().sum() + means_px.square().sum() + depths_c.square().sum()
    ).backward()

    assert means_w.grad is not None
    assert torch.isfinite(means_w.grad).all()


def test_project_gaussian_means_rejects_invalid_world_mean_shape() -> None:
    with pytest.raises(ValueError, match="means_w shape"):
        project_gaussian_means_world_to_pixels(torch.zeros(3), make_camera())


def test_project_gaussian_means_rejects_mismatched_dtype() -> None:
    with pytest.raises(ValueError, match="same dtype"):
        project_gaussian_means_world_to_pixels(
            torch.zeros((1, 3), dtype=torch.float64),
            make_camera(),
        )


def test_projects_covariance_with_perspective_depth_coupling() -> None:
    covariances_w = torch.tensor([[[4.0, 1.0, 2.0], [1.0, 9.0, 3.0], [2.0, 3.0, 16.0]]])
    means_c = torch.tensor([[2.0, 1.0, 4.0]])

    covariances_px = project_gaussian_covariances_world_to_pixels(
        covariances_w=covariances_w,
        means_c=means_c,
        rotation_wc=torch.eye(3),
        focal_lengths_px=torch.tensor([8.0, 12.0]),
        tan_half_fov=torch.ones(2),
    )

    # J = [[2, 0, -1], [0, 3, -0.75]] at this camera-space point.
    expected = torch.tensor([[[24.3, 6.0], [6.0, 76.8]]])
    assert covariances_px.shape == (1, 2, 2)
    torch.testing.assert_close(covariances_px, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fused_cached_covariance_projection_matches_torch() -> None:
    device = "cuda"
    covariance = torch.tensor(
        [
            [[4.0, 1.0, 2.0], [1.0, 9.0, 3.0], [2.0, 3.0, 16.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        device=device,
    )
    means = torch.tensor([[20.0, -12.0, 4.0], [1.0, 2.0, 3.0]], device=device)
    rotation = torch.tensor(
        [[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]], device=device
    )
    focal = torch.tensor([8.0, 12.0], device=device)
    tan_half_fov = torch.tensor([0.7, 0.5], device=device)

    expected = project_gaussian_covariances_camera_to_pixels(
        covariance, means, focal, tan_half_fov, 1.3, 0.3, rotation_wc=rotation
    )
    actual = project_cached_covariances_cuda(
        covariance, means, rotation, focal, tan_half_fov, 1.3, 0.3
    )

    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fused_world_covariance_gradients_match_torch() -> None:
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(9)
    factors = torch.randn((32, 3, 3), generator=generator, device=device)
    covariances = (factors @ factors.mT).requires_grad_()
    centers = torch.randn((32, 3), generator=generator, device=device) * 2
    centers[:, 2] = centers[:, 2].abs() + 0.5
    centers.requires_grad_()
    rotation = torch.tensor(
        [[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]], device=device
    )
    focal = torch.tensor([8.0, 12.0], device=device)
    fov = torch.tensor([0.7, 0.5], device=device)
    upstream = torch.randn((32, 2, 2), generator=generator, device=device)

    actual = ProjectWorldCovariances.apply(
        covariances, centers, rotation, focal, fov, 1.3, 0.3
    )
    expected = project_gaussian_covariances_camera_to_pixels(
        transform_gaussian_covariances_world_to_camera(covariances, rotation),
        centers,
        focal,
        fov,
        1.3,
        0.3,
    )
    inputs = (covariances, centers)
    actual_grad = torch.autograd.grad(actual, inputs, upstream)
    expected_grad = torch.autograd.grad(expected, inputs, upstream)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-4, rtol=2e-5)


def test_rotates_world_covariance_into_camera_frame() -> None:
    covariances_w = torch.diag(torch.tensor([1.0, 4.0, 9.0])).unsqueeze(0)
    rotation_wc = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    covariances_c = transform_gaussian_covariances_world_to_camera(
        covariances_w=covariances_w,
        rotation_wc=rotation_wc,
    )

    torch.testing.assert_close(
        covariances_c,
        torch.diag(torch.tensor([4.0, 1.0, 9.0])).unsqueeze(0),
    )


def test_projects_camera_covariance_into_pixel_space() -> None:
    covariances_c = torch.diag(torch.tensor([4.0, 1.0, 9.0])).unsqueeze(0)

    covariances_px = project_gaussian_covariances_camera_to_pixels(
        covariances_c=covariances_c,
        means_c=torch.tensor([[0.0, 0.0, 2.0]]),
        focal_lengths_px=torch.tensor([2.0, 2.0]),
        tan_half_fov=torch.ones(2),
    )

    torch.testing.assert_close(
        covariances_px, torch.diag(torch.tensor([4.3, 1.3])).unsqueeze(0)
    )


def test_covariance_projection_clamps_jacobian_to_offscreen_guard_band() -> None:
    covariances_c = torch.diag(torch.tensor([0.0, 0.0, 1.0])).unsqueeze(0)

    covariances_px = project_gaussian_covariances_camera_to_pixels(
        covariances_c=covariances_c,
        means_c=torch.tensor([[20.0, 0.0, 2.0]]),
        focal_lengths_px=torch.tensor([2.0, 2.0]),
        tan_half_fov=torch.tensor([0.5, 0.5]),
    )

    # x/z is clamped from 10 to 1.3 * 0.5 before constructing J.
    torch.testing.assert_close(
        covariances_px,
        torch.tensor([[[0.7225, 0.0], [0.0, 0.3]]]),
    )


def test_covariance_projection_can_disable_minimum_pixel_variance() -> None:
    covariances_px = project_gaussian_covariances_camera_to_pixels(
        covariances_c=torch.eye(3).unsqueeze(0),
        means_c=torch.tensor([[0.0, 0.0, 2.0]]),
        focal_lengths_px=torch.tensor([2.0, 2.0]),
        tan_half_fov=torch.ones(2),
        minimum_variance_px=0.0,
    )

    torch.testing.assert_close(covariances_px, torch.eye(2).unsqueeze(0))


@pytest.mark.parametrize(
    ("covariances_w", "means_c", "rotation_wc", "focal_lengths_px", "message"),
    [
        (
            torch.eye(3),
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.ones(2),
            "covariances_w shape",
        ),
        (
            torch.eye(3).unsqueeze(0),
            torch.zeros(3),
            torch.eye(3),
            torch.ones(2),
            "means_c shape",
        ),
        (
            torch.eye(3).repeat(2, 1, 1),
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.ones(2),
            "same batch size",
        ),
        (
            torch.eye(3).unsqueeze(0),
            torch.zeros((1, 3)),
            torch.eye(4),
            torch.ones(2),
            "rotation_wc shape",
        ),
        (
            torch.eye(3).unsqueeze(0),
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.ones(3),
            "focal_lengths_px shape",
        ),
    ],
)
def test_rejects_invalid_shapes(
    covariances_w: torch.Tensor,
    means_c: torch.Tensor,
    rotation_wc: torch.Tensor,
    focal_lengths_px: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        project_gaussian_covariances_world_to_pixels(
            covariances_w,
            means_c,
            rotation_wc,
            focal_lengths_px,
            torch.ones(2),
        )


def test_rejects_mismatched_dtypes() -> None:
    with pytest.raises(ValueError, match="same device and dtype"):
        project_gaussian_covariances_world_to_pixels(
            torch.eye(3, dtype=torch.float64).unsqueeze(0),
            torch.zeros((1, 3)),
            torch.eye(3, dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
        )


def test_rejects_integer_inputs() -> None:
    with pytest.raises(TypeError, match="floating-point dtype"):
        project_gaussian_covariances_world_to_pixels(
            torch.eye(3, dtype=torch.int64).unsqueeze(0),
            torch.zeros((1, 3), dtype=torch.int64),
            torch.eye(3, dtype=torch.int64),
            torch.ones(2, dtype=torch.int64),
            torch.ones(2, dtype=torch.int64),
        )


@pytest.mark.parametrize("count", [0, 1, 100])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_batched_tile_coverage_matches_grid_enumeration(count, device):
    generator = torch.Generator().manual_seed(123)
    boxes = torch.randint(-50, 80, (count, 4, 2), generator=generator).float()
    actual = splat_tile_coordinates(boxes.to(device), 35, 23, tile_size=8)
    assert actual.counts.shape == (count,)
    assert actual.coordinates.shape == (actual.splat_indices.numel(), 2)
    for index, box in enumerate(boxes):
        coordinates = actual.coordinates[actual.splat_indices == index]
        assert coordinates.shape[0] == actual.counts[index].item()
        lower = torch.floor(box.amin(dim=0) / 8).tolist()
        upper = torch.floor(box.amax(dim=0) / 8).tolist()
        expected = [
            [x, y]
            for y in range(3)
            for x in range(5)
            if lower[0] <= x <= upper[0] and lower[1] <= y <= upper[1]
        ]
        assert coordinates.device.type == device
        torch.testing.assert_close(
            coordinates.cpu(), torch.tensor(expected, dtype=torch.int64).reshape(-1, 2)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [[], [6, 1, 4]])
def test_fused_build_and_project_matches_separate_kernels(rows: list[int]) -> None:
    """Compare selected pixel covariances and all three input gradients."""
    rng = torch.Generator(device="cuda").manual_seed(42)
    logs = (torch.randn(8, 3, device="cuda", generator=rng) * 0.2).requires_grad_()
    quats = torch.randn(8, 4, device="cuda", generator=rng).requires_grad_()
    indices = torch.tensor(rows, device="cuda", dtype=torch.int64)
    xy = torch.randn(8, 2, device="cuda", generator=rng)
    means = torch.cat((xy, torch.full_like(xy[:, :1], 2.0)), dim=1).requires_grad_()
    rotation = torch.eye(3, device="cuda")
    focal = torch.tensor([13.0, 14.0], device="cuda")
    tan_half_fov = torch.tensor([0.4, 0.5], device="cuda")
    principal = torch.tensor([8.0, 9.0], device="cuda")
    selected = means[indices]
    camera_inputs = (selected, rotation, focal, tan_half_fov, 1.3, 0.3)
    world = build_covariance_from_parameters(
        logs, quats, validate_values=False, gaussian_indices=indices
    )
    expected = ProjectWorldCovariances.apply(world, *camera_inputs)
    actual, pixels, depths = ProjectSelectedGaussians.apply(
        logs, quats, indices, means, rotation, focal, principal, tan_half_fov, 1.3, 0.3
    )
    expected_pixels = selected[:, :2] / selected[:, 2:] * focal + principal
    torch.testing.assert_close(pixels, expected_pixels)
    torch.testing.assert_close(depths, selected[:, 2])
    torch.testing.assert_close(actual, expected)

    upstream = torch.randn(actual.shape, device="cuda", generator=rng)
    inputs = (logs, quats, means)
    upstream_pixels = torch.randn(pixels.shape, device="cuda", generator=rng)
    expected_grads = torch.autograd.grad(
        (expected, expected_pixels), inputs, (upstream, upstream_pixels)
    )
    actual_grads = torch.autograd.grad(
        (actual, pixels), inputs, (upstream, upstream_pixels)
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=5e-5, rtol=5e-5)
