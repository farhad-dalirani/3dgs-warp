from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.projections import (
    project_gaussian_covariances_camera_to_pixels,
    project_gaussian_means_camera_to_pixels,
    transform_gaussian_covariances_world_to_camera,
    transform_gaussian_means_world_to_camera,
)


class Renderer:
    """Render Gaussian models using shared projection and culling controls."""

    def __init__(
        self,
        culling: Culling,
        guard_band_factor: float,
        minimum_variance_px: float,
    ) -> None:
        """Create a renderer from its rendering components.

        Args:
            culling: Operations used to reject Gaussians that cannot contribute
                to the rendered image.
            guard_band_factor: Field-of-view guard-band multiplier used when
                projecting Gaussian covariances.
            minimum_variance_px: Isotropic pixel-space variance added to each
                projected covariance.
        """
        self.culling = culling
        self.guard_band_factor = guard_band_factor
        self.minimum_variance_px = minimum_variance_px

    def render(
        self,
        camera: Camera,
        gaussian_model: GaussianSplattingModel,
    ):

        all_means_w = gaussian_model.means_w
        all_covariances_w = gaussian_model.covariances_w

        # Transform Gaussians into camera coordinates.
        all_means_c = transform_gaussian_means_world_to_camera(
            means_w=all_means_w,
            camera=camera,
        )

        # Retain original IDs while filtering the aligned camera-space tensors.
        global_gaussian_indices = self.culling.indices_beyond_near_plane(
            means_c=all_means_c
        )
        visible_covariances_w = all_covariances_w[global_gaussian_indices]

        visible_means_c = all_means_c[global_gaussian_indices]
        visible_covariances_c = transform_gaussian_covariances_world_to_camera(
            covariances_w=visible_covariances_w,
            rotation_wc=camera.rotation,
        )

        # Project the surviving Gaussians into image space.
        visible_means_px, visible_depths_c = project_gaussian_means_camera_to_pixels(
            means_c=visible_means_c,
            camera=camera,
        )
        visible_covariances_px = project_gaussian_covariances_camera_to_pixels(
            covariances_c=visible_covariances_c,
            means_c=visible_means_c,
            focal_lengths_px=camera.focal_length,
            tan_half_fov=camera.tan_half_fov,
            guard_band_factor=self.guard_band_factor,
            minimum_variance_px=self.minimum_variance_px,
        )
