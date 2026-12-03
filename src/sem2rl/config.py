"""Central configuration."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Tuple

TASKS = {"lt": "o3", "gs": "o2", "rt": "o1"}


@dataclass
class EnvConfig:
    task: str = "lt"
    destination: str = "o3"
    n_neighbors: int = 10
    ego_feature_dim: int = 6
    n_waypoints: int = 3
    nav_dim: int = 9
    accel_range: Tuple[float, float] = (-5.0, 5.0)
    steering_range: Tuple[float, float] = (-0.6, 0.6)
    simulation_frequency: int = 15
    policy_frequency: int = 5
    duration: float = 75.0
    initial_vehicle_count: int = 10
    spawn_probability: float = 0.6
    pos_norm: float = 100.0
    vel_norm: float = 20.0
    ph_d_max: float = 1.5
    ph_look_gain: float = 0.9
    ph_look_min: float = 5.0
    ph_look_max: float = 12.0

    def __post_init__(self):
        assert self.task in TASKS, f"unknown task {self.task}"
        self.destination = TASKS[self.task]

    @property
    def obs_dim(self) -> int:
        return (self.n_neighbors + 1) * self.ego_feature_dim + self.nav_dim


@dataclass
class RewardConfig:
    r_collision: float = -50.0
    r_goal: float = 100.0
    r_wrong_exit: float = -50.0
    w_v: float = 1.0
    w_l: float = 1.0
    w_h: float = 1.0
    w_slow: float = 1.0
    sigma_v: float = 2.5
    sigma_l: float = 0.4
    sigma_h: float = 0.3
    v_min: float = 2.5
    v_star: float = 10.0
    a_lat_comf: float = 4.0
    curve_lookahead: float = 40.0


@dataclass
class SceneGraphConfig:
    d0: float = 30.0
    eps_tau: float = 1e-3
    eps_zero: float = 1e-12
    kappa: float = 0.25
    n_nodes_for_hmax: int = 11


@dataclass
class SEM2RLConfig:
    lam: float = 1.0
    beta_exp: float = 1.0
    backtracking_window: int = 20
    eps_z: float = 1e-6
    rho: float = 0.5
    per_alpha: float = 0.6
    per_beta0: float = 0.4
    per_eps: float = 1e-6
    omega: float = 1.0


@dataclass
class SACConfig:
    gamma: float = 0.995
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 100_000
    initial_alpha: float = 0.2
    actor_lr: float = 3e-4
    actor_lr_end: float = 1e-5
    critic_lr: float = 3e-3
    critic_lr_end: float = 1e-4
    grad_clip: float = 1.0
    hidden_latent: int = 128
    n_heads: int = 4
    actor_hidden: int = 64
    critic_hiddens: Tuple[int, int] = (128, 128)
    action_dim: int = 2


@dataclass
class TrainConfig:
    steps: int = 400_000
    seed: int = 0
    warmup_steps: int = 2_000
    updates_per_step: int = 1
    log_every_episodes: int = 10
    checkpoint_every_steps: int = 50_000
    eval_episodes_during_training: int = 20
    eval_interval_steps: int = 10_000


@dataclass
class ArchConfig:
    variant: str = ""


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    graph: SceneGraphConfig = field(default_factory=SceneGraphConfig)
    sem2rl: SEM2RLConfig = field(default_factory=SEM2RLConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    arch: ArchConfig = field(default_factory=ArchConfig)
    wrong_exit_by_lane: bool = False
    curve_v: bool = False

    def snapshot(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def make(task: str, variant: str = "", **overrides) -> "Config":
        cfg = Config()
        cfg.env.task = task
        cfg.env.destination = TASKS[task]
        if variant in ("", "ph"):
            cfg.arch.variant = variant
        else:
            raise ValueError(f"unknown variant {variant}")
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise KeyError(k)
            setattr(cfg, k, v)
        return cfg
