import torch
import torch.nn as nn

from gaussian_splatting.model.covariance import build_covariance_from_parameters
from gaussian_splatting.utils.nearest_neighbors import nearest_neighbor_distances


class GaussianSplattingModel(nn.Module):
    """Trainable 3D Gaussian parameters initialized from a sparse point cloud.

    Args:
        initial_pointcloud: Tuple containing world-space XYZ positions and RGB
            colors. Both tensors must have shape ``(N, 3)``, use the same
            floating dtype and device, and contain at least two points. Colors
            must be normalized to the range 0--1.
        initial_opacity: Initial activated opacity shared by all Gaussians.
            Must be strictly between zero and one.
    """

    def __init__(
        self,
        initial_pointcloud: tuple[torch.Tensor, torch.Tensor],
        initial_opacity: float = 0.1,
    ) -> None:
        super().__init__()
        xyz, colors = initial_pointcloud
        self._validate_initial_pointcloud(xyz, colors)

        self.means = self._initialize_means(xyz=xyz)
        self.colors = self._initialize_colors(colors=colors)
        self.quaternions = self._initialize_quaternions()
        self.opacity_logits = self._initialize_opacity_logits(
            initial_opacity=initial_opacity
        )
        self.log_scales = self._initialize_log_scales(xyz=xyz)

        self.validate_parameter_shapes()

    def _initialize_means(self, xyz: torch.Tensor) -> nn.Parameter:
        """Create the trainable Gaussian means from initial XYZ positions."""
        return nn.Parameter(xyz.detach().clone())

    def _initialize_colors(self, colors: torch.Tensor) -> nn.Parameter:
        """Create the trainable colors from initial normalized RGB values."""
        return nn.Parameter(colors.detach().clone())

    def _initialize_quaternions(self) -> nn.Parameter:
        """Create trainable identity quaternions in ``(qw, qx, qy, qz)`` order."""
        quaternions = torch.zeros(
            (self.num_gaussians, 4),
            dtype=self.dtype,
            device=self.device,
        )
        quaternions[:, 0] = 1.0
        return nn.Parameter(quaternions)

    def _initialize_opacity_logits(
        self,
        initial_opacity: float = 0.1,
    ) -> nn.Parameter:
        """Create trainable opacity logits initialized to one visible value."""
        if not 0.0 < initial_opacity < 1.0:
            raise ValueError("Initial opacity must be between 0 and 1")

        opacity = torch.full(
            (self.num_gaussians, 1),
            initial_opacity,
            dtype=self.dtype,
            device=self.device,
        )
        return nn.Parameter(torch.logit(opacity))

    def _initialize_log_scales(self, xyz: torch.Tensor) -> nn.Parameter:
        """Initialize isotropic log-scales from nearby point distances."""
        if self.num_gaussians < 2:
            raise ValueError(
                "At least two points are required to initialize Gaussian scales"
            )

        neighbor_count = min(3, self.num_gaussians - 1)
        neighbor_distances = nearest_neighbor_distances(
            points=xyz.to(dtype=torch.float32),
            k=neighbor_count,
        ).to(dtype=self.dtype)
        mean_squared_distance = neighbor_distances.square().mean(
            dim=-1,
            keepdim=True,
        )
        scales = mean_squared_distance.clamp_min(1e-7).sqrt()
        log_scales = scales.log().expand(-1, 3).contiguous()
        return nn.Parameter(log_scales)

    @property
    def means_w(self) -> torch.Tensor:
        """Return Gaussian means in world coordinates with shape ``(N, 3)``.

        This property returns the trainable ``means`` parameter directly,
        without making a copy, so gradients propagate to the model positions.
        """
        return self.means

    @property
    def num_gaussians(self) -> int:
        """Return the current number of Gaussian primitives."""
        return self.means.shape[0]

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype shared by the model's Gaussian parameters."""
        return self.means.dtype

    @property
    def device(self) -> torch.device:
        """Return the device containing the model's Gaussian parameters."""
        return self.means.device

    @property
    def opacities(self) -> torch.Tensor:
        """Return Gaussian opacities constrained to the range 0--1."""
        return torch.sigmoid(self.opacity_logits)

    @property
    def scales(self) -> torch.Tensor:
        """Return positive Gaussian axis scales with shape ``(N, 3)``."""
        return torch.exp(self.log_scales)

    @property
    def covariances_w(self) -> torch.Tensor:
        """Return world-space covariance matrices with shape ``(N, 3, 3)``.

        The matrices are derived from the trainable log-scales and
        quaternions, so gradients propagate to both parameters.
        """
        return build_covariance_from_parameters(
            log_scales=self.log_scales,
            qvec=self.quaternions,
        )

    @property
    def covariances(self) -> torch.Tensor:
        """Return world-space covariances as an alias for ``covariances_w``."""
        return self.covariances_w

    @property
    def appearance_parameters(self) -> dict[str, nn.Parameter]:
        """Return trainable appearance tensors keyed by their semantic name.

        Optimizer and density-control code can use this collection without
        depending on the current appearance representation. The RGB model has
        one ``colors`` parameter; a future spherical-harmonics model can expose
        separate DC and higher-order coefficient parameters instead.
        """
        return {"colors": self.colors}

    def evaluate_base_colors(self) -> torch.Tensor:
        """Return direction-independent RGB for inspection and diagnostics.

        Direct RGB is entirely direction-independent. A future spherical-
        harmonics representation will implement this interface using only its
        degree-zero coefficient, deliberately excluding directional terms.

        Returns:
            Base RGB colors with shape ``(N, 3)``. No copy is made, so callers
            may retain gradients when this method is used outside diagnostics.
        """
        return self.colors

    def evaluate_colors(self, view_directions_w: torch.Tensor) -> torch.Tensor:
        """Evaluate one RGB color per Gaussian for the requested view.

        The current RGB representation is view-independent, so validated view
        directions do not affect the returned colors. Keeping them in the
        interface allows spherical harmonics to replace direct RGB without
        changing renderer or training call sites.

        Args:
            view_directions_w: World-space viewing directions with shape
                ``(N, 3)``, one per Gaussian. Directions need not be normalized;
                a future directional appearance model is responsible for any
                normalization it requires.

        Returns:
            The trainable direct RGB parameter with shape ``(N, 3)``. No copy
            is made, so gradients propagate to ``colors``.

        Raises:
            TypeError: If ``view_directions_w`` is not floating point.
            ValueError: If its shape, device, or dtype does not match the
                Gaussian means, or if it contains a non-finite value.
        """
        if not torch.is_floating_point(view_directions_w):
            raise TypeError("View directions must have a floating-point dtype")
        if view_directions_w.shape != self.means.shape:
            raise ValueError(
                "Expected view_directions_w shape "
                f"{tuple(self.means.shape)}, received {tuple(view_directions_w.shape)}"
            )
        if (
            view_directions_w.device != self.device
            or view_directions_w.dtype != self.dtype
        ):
            raise ValueError(
                "View directions and model parameters must use the same device "
                "and dtype"
            )
        if not torch.isfinite(view_directions_w).all():
            raise ValueError("View directions must contain only finite values")

        return self.colors

    @torch.no_grad()
    def state_summary(self) -> dict[str, object]:
        """Return a compact snapshot of the model's current parameter state.

        The summary is intended for diagnostics and logging. Scalar values are
        copied to Python objects, so calling this method may synchronize a CUDA
        device.
        """
        parameter_shapes = {
            name: tuple(parameter.shape) for name, parameter in self.named_parameters()
        }
        return {
            "num_gaussians": self.num_gaussians,
            "device": str(self.device),
            "dtype": str(self.dtype).removeprefix("torch."),
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
            "parameter_shapes": parameter_shapes,
            "scale_range": (
                self.scales.min().item(),
                self.scales.max().item(),
            ),
            "opacity_range": (
                self.opacities.min().item(),
                self.opacities.max().item(),
            ),
        }

    def validate_parameter_shapes(self) -> None:
        """Validate that all trainable per-Gaussian parameters are aligned.

        Raises:
            RuntimeError: If any parameter does not have its expected shape
                for the current number of Gaussians.
        """
        expected_shapes = {
            "means": (self.num_gaussians, 3),
            "colors": (self.num_gaussians, 3),
            "quaternions": (self.num_gaussians, 4),
            "opacity_logits": (self.num_gaussians, 1),
            "log_scales": (self.num_gaussians, 3),
        }
        for name, expected_shape in expected_shapes.items():
            actual_shape = tuple(getattr(self, name).shape)
            if actual_shape != expected_shape:
                raise RuntimeError(
                    f"{name} has shape {actual_shape}; expected {expected_shape}"
                )

    @staticmethod
    def _validate_initial_pointcloud(
        xyz: torch.Tensor,
        colors: torch.Tensor,
    ) -> None:
        """Validate aligned XYZ and RGB tensors before creating parameters."""
        if not torch.is_floating_point(xyz):
            raise TypeError("Point positions must have a floating-point dtype")
        if not torch.is_floating_point(colors):
            raise TypeError("Point colors must have a floating-point dtype")
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(
                f"Expected point positions shape (N, 3), received {tuple(xyz.shape)}"
            )
        if colors.ndim != 2 or colors.shape[1] != 3:
            raise ValueError(
                f"Expected point colors shape (N, 3), received {tuple(colors.shape)}"
            )
        if xyz.shape != colors.shape:
            raise ValueError(
                "Point positions and colors must have the same shape; "
                f"received {tuple(xyz.shape)} and {tuple(colors.shape)}"
            )
        if xyz.shape[0] < 2:
            raise ValueError("The initial point cloud must contain at least two points")
        if xyz.dtype != colors.dtype or xyz.device != colors.device:
            raise ValueError(
                "Point positions and colors must use the same dtype and device"
            )
        if not torch.isfinite(xyz).all():
            raise ValueError("Point positions must contain only finite values")
        if not torch.isfinite(colors).all():
            raise ValueError("Point colors must contain only finite values")
        if torch.any((colors < 0) | (colors > 1)):
            raise ValueError("Point colors must be in the range [0, 1]")
