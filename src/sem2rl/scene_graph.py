"""Dynamic traffic scene graph and dual-scale structural-entropy risk."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SceneGraphConfig
from .structural_entropy import structural_entropy_2d


@dataclass
class SceneState:
    positions: np.ndarray
    velocities: np.ndarray
    headings: np.ndarray

    @property
    def n(self) -> int:
        return len(self.positions)


def ittc_weights(scene: SceneState, cfg: SceneGraphConfig) -> np.ndarray:
    p = scene.positions
    v = scene.velocities
    dp = p[None, :, :] - p[:, None, :]
    dv = v[None, :, :] - v[:, None, :]
    dot = (dp * dv).sum(axis=-1)
    dv_sq = (dv * dv).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = -dot / np.maximum(dv_sq, 1e-12)
    dist = np.linalg.norm(dp, axis=-1)
    w = np.where(
        (dot < 0) & (dv_sq > 0),
        (1.0 / np.maximum(tau, cfg.eps_tau))
        * np.exp(-dist / cfg.d0),
        0.0,
    )
    w = np.where(dv_sq > 0, w, 0.0)
    w = np.triu(w, 1) + np.triu(w, 1).T
    w[w < cfg.eps_zero] = 0.0
    return w


class SceneRisk:
    def __init__(self, cfg: SceneGraphConfig):
        self.cfg = cfg
        self._h_ego_prev: float | None = None

    def reset(self):
        self._h_ego_prev = None

    def global_graph(self, scene: SceneState) -> tuple[np.ndarray, np.ndarray]:
        w = ittc_weights(scene, self.cfg)
        return self._induce(w, active=np.any(w > 0, axis=1))

    def ego_star_graph(self, scene: SceneState) -> tuple[np.ndarray, np.ndarray]:
        w = ittc_weights(scene, self.cfg)
        keep = (w[0, :] > 0) | (np.arange(scene.n) == 0)
        ego_w = np.zeros_like(w)
        ego_w[0, :] = w[0, :]
        ego_w[:, 0] = w[:, 0]
        return self._induce(ego_w, active=keep)

    @staticmethod
    def _induce(w: np.ndarray, active: np.ndarray):
        idx = np.flatnonzero(active)
        return idx, w[np.ix_(idx, idx)]

    def h_global(self, scene: SceneState) -> float:
        _, adj = self.global_graph(scene)
        if adj.shape[0] < 2 or not np.any(adj > 0):
            return self.h_max
        return structural_entropy_2d(adj)

    def h_ego_star(self, scene: SceneState) -> float:
        idx, adj = self.ego_star_graph(scene)
        if adj.shape[0] < 2 or not np.any(adj > 0):
            return 0.0
        return structural_entropy_2d(adj)

    @property
    def h_max(self) -> float:
        return np.log2(self.cfg.n_nodes_for_hmax)

    @property
    def sigma(self) -> float:
        return self.cfg.kappa * self.h_max

    def r_macro(self, scene: SceneState) -> float:
        return self.r_macro_from_h(self.h_global(scene))

    def r_macro_from_h(self, h: float) -> float:
        return float(np.exp(-(h ** 2) / (2 * self.sigma ** 2)))

    def r_micro(self, scene: SceneState) -> float:
        h = self.h_ego_star(scene)
        if self._h_ego_prev is None:
            self._h_ego_prev = h
            return 0.0
        micro = abs(h - self._h_ego_prev)
        self._h_ego_prev = h
        return float(micro)

    def entropy_collapse(self, h_prev: float, h_curr: float) -> float:
        return max(0.0, h_prev - h_curr)
