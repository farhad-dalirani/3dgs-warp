from math import isqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn as nn

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.covariance import build_covariance_from_parameters
from gaussian_splatting.model.spherical_harmonics import (
    MAX_SH_DEGREE,
    evaluate_indexed_sh_colors,
    evaluate_sh_colors,
    initialize_sh_coefficients,
    sh_coefficient_count,
    sh_dc_to_rgb,
)
from gaussian_splatting.utils.nearest_neighbors import nearest_neighbor_distances


class GaussianSplattingModel(nn.Module):
    """Trainable 3D Gaussian parameters initialized from a sparse point cloud.

    Args:
        initial_pointcloud: Tuple containing world-space XYZ positions and RGB
            colors. Both tensors must have shape (N, 3), use the same
            floating dtype and device, and contain at least two points. Colors
            must be normalized to the range 0--1.
        initial_opacity: Initial activated opacity shared by all Gaussians.
            Must be strictly between zero and one.
        max_sh_degree: Highest allocated spherical-harmonic degree.
    """

    def __init__(
        self,
        initial_pointcloud: tuple[torch.Tensor, torch.Tensor],
        initial_opacity: float = 0.1,
        max_sh_degree: int = MAX_SH_DEGREE,
    ) -> None:
        """Initialize geometry and appearance with only the DC band active."""
        super().__init__()
        xyz, colors = initial_pointcloud
        self._validate_initial_pointcloud(xyz, colors)

        self.means = self._initialize_means(xyz=xyz)

        coefficients = initialize_sh_coefficients(colors.detach(), max_sh_degree)
        self.sh_dc = nn.Parameter(coefficients[:, :1].contiguous())
        self.sh_rest = nn.Parameter(coefficients[:, 1:].contiguous())
        self.max_sh_degree = max_sh_degree
        self._active_sh_degree = 0

        self.quaternions = self._initialize_quaternions()

        self.opacity_logits = self._initialize_opacity_logits(
            initial_opacity=initial_opacity
        )

        self.log_scales = self._initialize_log_scales(xyz=xyz)

        self.validate_parameter_shapes()

    def _initialize_means(self, xyz: torch.Tensor) -> nn.Parameter:
        """Create the trainable Gaussian means from initial XYZ positions."""
        return nn.Parameter(xyz.detach().clone())

    def _initialize_quaternions(self) -> nn.Parameter:
        """Create trainable identity quaternions in (qw, qx, qy, qz) order."""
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
        """Return Gaussian means in world coordinates with shape (N, 3).

        This property returns the trainable means parameter directly,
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
        """Return positive Gaussian axis scales with shape (N, 3)."""
        return torch.exp(self.log_scales)

    @property
    def covariances_w(self) -> torch.Tensor:
        """Return world-space covariance matrices with shape (N, 3, 3).

        The matrices are derived from the trainable log-scales and
        quaternions, so gradients propagate to both parameters.
        """
        return self.compute_covariances_w()

    def compute_covariances_w(
        self,
        *,
        validate_values: bool = True,
        gaussian_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build world-space covariances in model order or selected row order.

        Args:
            validate_values: Check quaternion norms. Trusted CUDA rendering
                can skip this device-synchronizing check.
            gaussian_indices: Optional int64 row IDs on the model device.

        Returns:
            A tensor of shape (M, 3, 3), where M is the number of selected
            rows or the full Gaussian count when no selection is supplied.
        """
        return build_covariance_from_parameters(
            log_scales=self.log_scales,
            qvec=self.quaternions,
            validate_values=validate_values,
            gaussian_indices=gaussian_indices,
        )

    @property
    def appearance_parameters(self) -> dict[str, nn.Parameter]:
        """Return separate trainable tensors for DC and higher-order bands."""
        return {"sh_dc": self.sh_dc, "sh_rest": self.sh_rest}

    @property
    def active_sh_degree(self) -> int:
        """Return the highest degree currently used for rendering."""
        return self._active_sh_degree

    def set_active_sh_degree(self, degree: int) -> None:
        """Select the highest SH band used for rendering.

        Args:
            degree: Active degree between zero and the model's maximum.

        Raises:
            TypeError: If the degree is not an integer.
            ValueError: If the degree is outside the supported range.
        """
        sh_coefficient_count(degree)
        if degree > self.max_sh_degree:
            raise ValueError("Active SH degree exceeds the model's maximum")
        self._active_sh_degree = degree

    def evaluate_base_colors(self) -> torch.Tensor:
        """Decode the degree-zero coefficients for direction-independent RGB."""
        return sh_dc_to_rgb(self.sh_dc[:, 0])

    def evaluate_colors(
        self,
        view_directions_w: torch.Tensor,
        *,
        gaussian_indices: torch.Tensor | None = None,
        degree: int | None = None,
        validate_values: bool = True,
    ) -> torch.Tensor:
        """Evaluate RGB for the requested directions through the selected degree.

        Args:
            view_directions_w: World-space camera-to-Gaussian directions with
                shape (N, 3). Directions need not be normalized.
            gaussian_indices: Optional one-dimensional tensor of model rows
                aligned with the directions. Defaults to all Gaussian rows.
            degree: Highest band to include. Defaults to the active degree.
            validate_values: Whether to check directions for finite values.
                Trusted CUDA callers can pass False with in-range, nonnegative
                model row IDs to use indexed evaluation.

        Returns:
            Differentiable RGB tensor of shape (N, 3) in the model dtype.
            Directional bands are evaluated in float32 by Warp.

        Raises:
            TypeError: If a tensor or degree has an incompatible dtype.
            ValueError: If the degree, shape, device, or directions are invalid.
        """
        if not torch.is_floating_point(view_directions_w):
            raise TypeError("View directions must have a floating-point dtype")
        count = self.num_gaussians
        if gaussian_indices is not None:
            if gaussian_indices.ndim != 1 or gaussian_indices.device != self.device:
                raise ValueError(
                    "Gaussian indices must be a vector on the model device"
                )
            if gaussian_indices.dtype != torch.int64:
                raise TypeError("Gaussian indices must have dtype torch.int64")
            count = len(gaussian_indices)
        if view_directions_w.shape != (count, 3):
            raise ValueError(
                "Expected view_directions_w shape "
                f"{(count, 3)}, received {tuple(view_directions_w.shape)}"
            )
        if (
            view_directions_w.device != self.device
            or view_directions_w.dtype != self.dtype
        ):
            raise ValueError(
                "View directions and model parameters must use the same device "
                "and dtype"
            )
        if validate_values and not torch.isfinite(view_directions_w).all():
            raise ValueError("View directions must contain only finite values")

        degree = self.active_sh_degree if degree is None else degree
        coefficient_count = sh_coefficient_count(degree)
        if degree > self.max_sh_degree:
            raise ValueError("Requested SH degree exceeds the model's maximum")
        if (
            degree > 0
            and gaussian_indices is not None
            and not validate_values
            and self.device.type == "cuda"
            and self.dtype == torch.float32
        ):
            return evaluate_indexed_sh_colors(
                self.sh_dc, self.sh_rest, gaussian_indices, view_directions_w, degree
            )
        dc = self.sh_dc if gaussian_indices is None else self.sh_dc[gaussian_indices]
        if degree == 0:
            return sh_dc_to_rgb(dc[:, 0])
        higher_bands = self.sh_rest[:, : coefficient_count - 1]
        if gaussian_indices is not None:
            higher_bands = higher_bands[gaussian_indices]
        return evaluate_sh_colors(
            torch.cat((dc, higher_bands), dim=1).float(),
            view_directions_w.float(),
            degree,
        ).to(dtype=self.dtype)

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
            "sh_dc": (self.num_gaussians, 1, 3),
            "sh_rest": (
                self.num_gaussians,
                sh_coefficient_count(self.max_sh_degree) - 1,
                3,
            ),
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

    @classmethod
    def from_parameter_state(
        cls,
        parameter_state: dict[str, torch.Tensor],
        *,
        active_sh_degree: int = 0,
    ) -> "GaussianSplattingModel":
        """Construct a model directly from saved trainable parameters.

        This bypasses point-cloud initialization and nearest-neighbor scale
        estimation. All tensors are cloned into new nn.Parameter objects.

        Args:
            parameter_state: Saved means, quaternions, opacity logits, log
                scales, and the SH coefficient tensors sh_dc and sh_rest.
            active_sh_degree: Highest SH degree used for rendering.

        Returns:
            Model containing independent copies of the supplied parameters.

        Raises:
            KeyError: If a required parameter is absent.
            TypeError: If a value is not a floating-point tensor.
            ValueError: If parameter devices or dtypes differ.
            RuntimeError: If parameter shapes are not aligned.
        """
        return cls._from_parameter_state(
            parameter_state, active_sh_degree=active_sh_degree, copy_parameters=True
        )

    @classmethod
    def _from_parameter_state(
        cls,
        parameter_state: dict[str, torch.Tensor],
        *,
        active_sh_degree: int,
        copy_parameters: bool,
    ) -> "GaussianSplattingModel":
        """Validate parameter tensors and optionally take ownership of their storage."""
        required_names = (
            "means",
            "sh_dc",
            "sh_rest",
            "quaternions",
            "opacity_logits",
            "log_scales",
        )
        parameters = {name: parameter_state[name] for name in required_names}
        for name, tensor in parameters.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a tensor")
            if not torch.is_floating_point(tensor):
                raise TypeError(f"{name} must have a floating-point dtype")

        means = parameters["means"]
        if any(
            tensor.device != means.device or tensor.dtype != means.dtype
            for tensor in parameters.values()
        ):
            raise ValueError("Saved model parameters must use one device and dtype")

        higher_bands = parameters["sh_rest"]
        if higher_bands.ndim != 3:
            raise RuntimeError("Saved higher-order SH coefficients must be 3D")
        coefficient_count = higher_bands.shape[1] + 1
        max_sh_degree = isqrt(coefficient_count) - 1
        if sh_coefficient_count(max_sh_degree) != coefficient_count:
            raise ValueError("Saved SH coefficients must contain complete bands")

        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.max_sh_degree = max_sh_degree
        model.set_active_sh_degree(active_sh_degree)
        for name, tensor in parameters.items():
            value = tensor.detach()
            if copy_parameters:
                value = value.clone()
            setattr(model, name, nn.Parameter(value))
        model.validate_parameter_shapes()
        return model

    def save(self, path: str | Path, camera: "Camera | None" = None) -> None:
        """Save the trained Gaussian parameters and an optional default camera.

        Replace the destination atomically after writing the full artifact.

        Args:
            path: Destination file. Missing parent directories are created.
            camera: Optional camera to store alongside the Gaussian model.

        Notes:
            Optimizer, scheduler, iteration, and random-number-generator state
            are not included; this is a model artifact, not a training
            checkpoint.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        )
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                torch.save(
                    {
                        "artifact_type": "gaussian_splatting_model",
                        "active_sh_degree": self.active_sh_degree,
                        "parameter_state": {
                            name: tensor.detach().cpu()
                            for name, tensor in self.state_dict().items()
                        },
                        "camera": camera.to_state() if camera is not None else None,
                    },
                    temporary,
                )
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def save_ply(self, path: str | Path) -> None:
        """Save the model in GraphDeco's binary Gaussian Splat PLY format.

        Each Gaussian becomes one vertex with little-endian float32 fields
        for its world-space center, zero-filled normals, spherical harmonic
        coefficients, opacity logit, log scales, and raw quaternion in
        (w, x, y, z) order. Readers apply the sigmoid to opacity, exponentiate
        the scales, and normalize the quaternion.

        The DC coefficients are stored in RGB order. Higher-order
        coefficients are grouped by color channel with all configured bands
        present. Coefficients above the active degree are written as zeros
        so readers that enable all bands use the same active coefficients
        as the model.

        Args:
            path: Destination PLY file. Missing parent directories are created.

        Raises:
            OSError: If creating directories, writing the file, or replacing
                the destination fails.

        Notes:
            Parameters are transferred to the CPU in batches to limit
            temporary memory. The destination is replaced atomically after
            the entire file has been written.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        rest_count = self.sh_rest.shape[1]
        active_rest_count = sh_coefficient_count(self.active_sh_degree) - 1
        properties = [
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            *(f"f_dc_{i}" for i in range(3)),
            *(f"f_rest_{i}" for i in range(3 * rest_count)),
            "opacity",
            *(f"scale_{i}" for i in range(3)),
            *(f"rot_{i}" for i in range(4)),
        ]
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {self.num_gaussians}",
            *(f"property float {name}" for name in properties),
            "end_header",
        ]
        temporary = NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        )
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(("\n".join(header) + "\n").encode("ascii"))
                batch_size = 65536
                for start in range(0, self.num_gaussians, batch_size):
                    stop = min(start + batch_size, self.num_gaussians)
                    rows = slice(start, stop)
                    vertices = np.zeros((stop - start, len(properties)), dtype="<f4")
                    vertices[:, :3] = self.means[rows].detach().float().cpu().numpy()
                    vertices[:, 6:9] = (
                        self.sh_dc[rows, 0].detach().float().cpu().numpy()
                    )
                    rest = vertices[:, 9 : 9 + 3 * rest_count].reshape(
                        len(vertices), 3, rest_count
                    )
                    active = (
                        self.sh_rest[rows, :active_rest_count].detach().float().cpu()
                    )
                    rest[:, :, :active_rest_count] = active.transpose(1, 2).numpy()
                    vertices[:, -8:-7] = (
                        self.opacity_logits[rows].detach().float().cpu().numpy()
                    )
                    vertices[:, -7:-4] = (
                        self.log_scales[rows].detach().float().cpu().numpy()
                    )
                    vertices[:, -4:] = (
                        self.quaternions[rows].detach().float().cpu().numpy()
                    )
                    temporary.write(memoryview(vertices).cast("B"))
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple["GaussianSplattingModel", "Camera | None"]:
        """Load trained Gaussian parameters and an optional stored camera.

        Args:
            path: Model artifact containing the saved SH parameters and
                active degree.
            device: Destination device or "auto". Automatic placement
                selects CUDA when available and CPU otherwise.

        Returns:
            (model, camera) where camera is None when the artifact
            was saved without one.
        """
        destination_device = cls._resolve_load_device(device)
        artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(artifact, dict):
            raise ValueError("Gaussian model artifact must contain a dictionary")
        if artifact.get("artifact_type") != "gaussian_splatting_model":
            raise ValueError("Unsupported or missing Gaussian model artifact type")
        parameter_state = artifact.get("parameter_state")
        if not isinstance(parameter_state, dict):
            raise ValueError("Gaussian model artifact has no parameter state")
        state_on_device = {}
        for name, tensor in parameter_state.items():
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Saved parameter {name} must be a tensor")
            state_on_device[name] = tensor.to(destination_device)

        model_dtype = state_on_device["means"].dtype
        camera_state = artifact.get("camera")
        camera = (
            Camera.from_state(
                camera_state,
                device=destination_device,
                dtype=model_dtype,
            )
            if camera_state is not None
            else None
        )
        # Each CUDA upload owns independent storage. CPU tensors may share
        # storage through the serialized checkpoint, so keep copying them.
        model = cls._from_parameter_state(
            state_on_device,
            active_sh_degree=artifact["active_sh_degree"],
            copy_parameters=destination_device.type == "cpu",
        )
        return model, camera

    @staticmethod
    def _resolve_load_device(device: str | torch.device) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            resolved = torch.device(device)
        except (RuntimeError, TypeError) as error:
            raise ValueError(f"Invalid model device: {device}") from error
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for the model but is unavailable")
        return resolved
