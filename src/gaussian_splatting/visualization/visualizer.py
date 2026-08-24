from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import rerun as rr

from gaussian_splatting.config import VisualizerConfig


class Visualizer:

    def __init__(
        self,
        spawn: bool = True,
        save: bool = True,
        output_dir: str | Path = "outputs/rerun",
        colmap_point_radius: float = 0.01,
        max_colmap_points: int | None = 1_000_000,
    ) -> None:
        self.spawn = spawn

        # Initiate Rerun and persist every visualization in a unique recording.
        rr.init("3DGaussianSplatting", spawn=self.spawn)
        self.recording_path: Path | None = None
        sinks = []

        if self.spawn:
            sinks.append(rr.GrpcSink())

        if save:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.recording_path = (
                output_dir / f"run_{run_id}_{uuid4().hex[:8]}.rrd"
            )
            sinks.append(rr.FileSink(self.recording_path))

        if sinks:
            rr.set_sinks(*sinks)

        # Configs related to visualization of COLMAP structure from motion (sfm)
        self.colmap_point_radius = colmap_point_radius
        self.max_colmap_points = max_colmap_points

    def log_colmap_sparse_points(self, xyz: np.ndarray, rgb: np.ndarray) -> None:

        assert (
            xyz.shape == rgb.shape
        ), "Input pointcloud and its corresponding color should have same shape."

        if (
            self.max_colmap_points is not None
            and len(xyz) > self.max_colmap_points
        ):
            idx = np.random.choice(
                len(xyz),
                self.max_colmap_points,
                replace=False,
            )
            xyz_vis = xyz[idx]
            rgb_vis = rgb[idx]
        else:
            xyz_vis = xyz
            rgb_vis = rgb

        rr.log(
            "world/colmap_points",
            rr.Points3D(
                positions=xyz_vis,
                colors=rgb_vis,
                radii=self.colmap_point_radius,
            ),
        )


def create_visualizer(config: VisualizerConfig) -> Visualizer:
    return Visualizer(
        spawn=config.spawn,
        save=config.save,
        output_dir=config.output_dir,
        colmap_point_radius=config.colmap_point_radius,
        max_colmap_points=config.max_colmap_points,
    )
