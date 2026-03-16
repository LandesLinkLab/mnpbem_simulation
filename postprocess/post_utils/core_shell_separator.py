import os
import sys
import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any


class CoreShellSeparator(object):

    def __init__(self,
            config: Dict[str, Any]) -> None:
        self.config = config
        self._is_core_shell = False
        self._sizes = []  # type: List[float]
        self._centers = []  # type: List[np.ndarray]
        self._thresholds = []  # type: List[float]
        self._rotation_angle = 0.0
        self._tilt_angle = 0.0
        self._tilt_axis = np.array([0.0, 1.0, 0.0])
        self._setup_geometry()

    def _setup_geometry(self) -> None:
        shell_layers = self.config.get('shell_layers', [])
        if not shell_layers:
            return

        core_size = self.config.get('core_size', 30)
        self._sizes = [core_size]
        for thickness in shell_layers:
            self._sizes.append(self._sizes[-1] + 2 * thickness)

        self._is_core_shell = True

        structure = self.config.get('structure', '')
        if 'dimer' in structure:
            gap = self.config.get('gap', 10)
            offset = self.config.get('offset', [0, 0, 0])
            total_size = self._sizes[-1]
            shift = (total_size + gap) / 2.0
            self._centers = [
                np.array([-shift, 0.0, 0.0]),
                np.array([shift + offset[0], offset[1], offset[2]]),
            ]
            self._rotation_angle = float(self.config.get('rotation_angle', 0))
            self._tilt_angle = float(self.config.get('tilt_angle', 0))
            self._tilt_axis = np.array(
                self.config.get('tilt_axis', [0, 1, 0]), dtype = float
            )
        else:
            # Monomer: center at origin
            self._centers = [np.array([0.0, 0.0, 0.0])]

        # Thresholds between consecutive layers
        # Rounded cube의 max Chebyshev = size/2 (flat face)
        # 다음 layer의 min Chebyshev > size/2 (corner에서도)
        # → threshold = inner layer의 size/2로 설정하면 정확히 분리됨
        for i in range(len(self._sizes) - 1):
            threshold = self._sizes[i] / 2.0
            self._thresholds.append(threshold)

    def is_core_shell_structure(self) -> bool:
        return self._is_core_shell

    def _rotation_matrix(self,
            angle_deg: float,
            axis: np.ndarray) -> np.ndarray:
        # Rodrigues' rotation formula
        angle = np.radians(angle_deg)
        axis = axis / (np.linalg.norm(axis) + 1e-30)
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        return R

    def _get_inverse_rotation(self,
            particle_idx: int) -> Optional[np.ndarray]:
        # Only particle 2 (idx=1) in dimer has rotation
        if particle_idx == 0 or len(self._centers) == 1:
            return None

        if self._rotation_angle == 0 and self._tilt_angle == 0:
            return None

        # Forward: rotate around z, then tilt around tilt_axis
        # Inverse: undo tilt, then undo z-rotation
        R_z = self._rotation_matrix(self._rotation_angle, np.array([0.0, 0.0, 1.0]))
        R_tilt = self._rotation_matrix(self._tilt_angle, self._tilt_axis)
        R_inv = R_z.T @ R_tilt.T
        return R_inv

    def _chebyshev_distance(self,
            centroids: np.ndarray,
            center: np.ndarray,
            inv_rotation: Optional[np.ndarray] = None) -> np.ndarray:
        local = centroids - center
        if inv_rotation is not None:
            local = local @ inv_rotation.T
        return np.max(np.abs(local), axis = 1)

    def classify_faces(self,
            centroids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_faces = len(centroids)
        layer_indices = np.zeros(n_faces, dtype = int)
        particle_indices = np.zeros(n_faces, dtype = int)

        if len(self._centers) == 1:
            # Monomer
            inv_rot = self._get_inverse_rotation(0)
            cheby_dist = self._chebyshev_distance(
                centroids, self._centers[0], inv_rot
            )
        else:
            # Dimer — assign each face to nearest particle (Euclidean)
            dist_to_p1 = np.linalg.norm(centroids - self._centers[0], axis = 1)
            dist_to_p2 = np.linalg.norm(centroids - self._centers[1], axis = 1)
            p2_mask = dist_to_p2 < dist_to_p1
            particle_indices[p2_mask] = 1

            cheby_dist = np.empty(n_faces, dtype = float)

            p1_mask = ~p2_mask
            if np.any(p1_mask):
                inv_rot_p1 = self._get_inverse_rotation(0)
                cheby_dist[p1_mask] = self._chebyshev_distance(
                    centroids[p1_mask], self._centers[0], inv_rot_p1
                )
            if np.any(p2_mask):
                inv_rot_p2 = self._get_inverse_rotation(1)
                cheby_dist[p2_mask] = self._chebyshev_distance(
                    centroids[p2_mask], self._centers[1], inv_rot_p2
                )

        # Classify layers based on thresholds
        for i, threshold in enumerate(self._thresholds):
            layer_indices[cheby_dist > threshold] = i + 1

        return layer_indices, particle_indices

    def get_core_mask(self,
            centroids: np.ndarray) -> np.ndarray:
        layer_indices, _ = self.classify_faces(centroids)
        return layer_indices == 0

    def get_shell_mask(self,
            centroids: np.ndarray) -> np.ndarray:
        layer_indices, _ = self.classify_faces(centroids)
        # Outermost layer
        return layer_indices == len(self._sizes) - 1

    def get_cutaway_mask(self,
            centroids: np.ndarray,
            vertices: Optional[np.ndarray] = None,
            faces: Optional[np.ndarray] = None) -> np.ndarray:
        # y >= 0: show all faces (shell visible from outside)
        # y < 0: show core only (shell removed to expose core)
        layer_indices, _ = self.classify_faces(centroids)
        core_mask = layer_indices == 0

        if vertices is not None and faces is not None:
            # Vertex-based: shell face는 모든 vertex가 y>=0일 때만 표시
            faces_int = faces.astype(np.int64) - 1  # 1-based → 0-based

            if np.issubdtype(faces.dtype, np.floating):
                nan_mask = np.isnan(faces)
                faces_int[nan_mask] = 0
                vert_y = vertices[faces_int.ravel(), 1].reshape(len(faces), -1)
                vert_y[nan_mask] = np.inf
            else:
                vert_y = vertices[faces_int.ravel(), 1].reshape(len(faces), -1)

            min_y = vert_y.min(axis = 1)

            # Shell: min_y >= 0 이어야 표시, Core: 항상 표시
            upper_half = np.ones(len(centroids), dtype = bool)
            shell_mask = ~core_mask
            upper_half[shell_mask & (min_y < 0)] = False
        else:
            # Fallback: centroid 기준
            upper_half = centroids[:, 1] >= 0

        return upper_half | core_mask
