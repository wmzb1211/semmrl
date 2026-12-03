"""Unsignalized-intersection MDP on highway-env."""
from __future__ import annotations

import numpy as np
import gymnasium as gym

from highway_env.envs.intersection_env import IntersectionEnv
from highway_env.road.lane import CircularLane

from .config import Config
from .scene_graph import SceneState


class SEM2RLIntersectionEnv(IntersectionEnv):

    def __init__(self, cfg: Config, render_mode: str | None = None):
        self.cfg = cfg
        ec = cfg.env
        rc = cfg.reward
        conf = dict(
            observation={
                "type": "Kinematics",
                "vehicles_count": ec.n_neighbors + 1,
                "features": ["presence", "x", "y", "vx", "vy", "cos_h",
                             "sin_h"],
                "absolute": True,
                "flatten": False,
                "observe_intentions": False,
            },
            action={
                "type": "ContinuousAction",
                "longitudinal": True,
                "lateral": True,
                "dynamical": True,
                "acceleration_range": list(ec.accel_range),
                "steering_range": list(ec.steering_range),
            },
            duration=ec.duration,
            simulation_frequency=ec.simulation_frequency,
            policy_frequency=ec.policy_frequency,
            destination=ec.destination,
            controlled_vehicles=1,
            initial_vehicle_count=ec.initial_vehicle_count,
            spawn_probability=ec.spawn_probability,
            collision_reward=rc.r_collision,
            arrived_reward=rc.r_goal,
            offroad_terminal=True,
            normalize_reward=False,
            render_mode=render_mode,
            disable_env_checker=True,
        )
        super().__init__(config=conf)

    def ego(self):
        return self.vehicle

    def scene_state(self) -> SceneState:
        ego = self.vehicle
        others = sorted(
            (v for v in self.road.vehicles if v is not ego),
            key=lambda v: np.linalg.norm(v.position - ego.position),
        )[: self.cfg.env.n_neighbors]
        vehicles = [ego] + others
        pos = np.array([v.position for v in vehicles], dtype=np.float64)
        vel = np.array([v.velocity for v in vehicles], dtype=np.float64)
        head = np.array([v.heading for v in vehicles], dtype=np.float64)
        return SceneState(positions=pos, velocities=vel, headings=head)

    def _rotate(self, vec: np.ndarray, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        return np.array([c * vec[0] + s * vec[1],
                         -s * vec[0] + c * vec[1]])

    def observe(self) -> np.ndarray:
        ec = self.cfg.env
        scene = self.scene_state()
        ego = self.vehicle

        feats = []
        for i in range(scene.n):
            dp = self._rotate(scene.positions[i] - ego.position, ego.heading)
            dv = self._rotate(scene.velocities[i] - ego.velocity, ego.heading)
            h = scene.headings[i] - ego.heading
            feats.append([
                dp[0] / ec.pos_norm,
                dp[1] / ec.pos_norm,
                dv[0] / ec.vel_norm,
                dv[1] / ec.vel_norm,
                np.cos(h),
                np.sin(h),
            ])
        while len(feats) < ec.n_neighbors + 1:
            feats.append([0.0] * ec.ego_feature_dim)

        goal = ego.destination
        d_goal = self._rotate(goal - ego.position, ego.heading)
        goal_feat = [d_goal[0] / ec.pos_norm, d_goal[1] / ec.pos_norm]
        dist_center = float(np.linalg.norm(ego.position))
        center_feat = [dist_center / ec.pos_norm]

        wp_feat = []
        for d in np.linspace(10.0, 30.0, ec.n_waypoints):
            wp = self._route_point_ahead(float(d))
            rwp = self._rotate(wp - ego.position, ego.heading)
            wp_feat += [rwp[0] / ec.pos_norm, rwp[1] / ec.pos_norm]

        obs = np.concatenate([
            np.array(feats, dtype=np.float64).flatten(),
            np.array(goal_feat + center_feat + wp_feat, dtype=np.float64),
        ])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def _route_point_ahead(self, dist_ahead: float) -> np.ndarray:
        ego = self.vehicle
        route = getattr(ego, "route", None) or [ego.lane_index]
        remaining = dist_ahead
        for lane_index in route:
            lane = self.road.network.get_lane(lane_index)
            long, _ = lane.local_coordinates(ego.position)
            if long < 0:
                long = 0.0
            if lane.length - long >= remaining:
                return lane.position(long + remaining, 0.0)
            remaining -= max(lane.length - long, 0.0)
        return ego.destination

    def _decode_ph(self, action: np.ndarray) -> np.ndarray:
        ec = self.cfg.env
        ego = self.vehicle
        a_s_n, d_n = float(action[0]), float(action[1])
        d = ec.ph_d_max * d_n
        v = max(float(ego.speed), 0.0)
        look = float(np.clip(ec.ph_look_gain * v,
                             ec.ph_look_min, ec.ph_look_max))
        pos = np.asarray(ego.position, dtype=np.float64)
        tgt = np.asarray(self._route_point_ahead(look), dtype=np.float64)
        to_t = tgt - pos
        n = float(np.linalg.norm(to_t))
        if n < 1e-3:
            return np.array([a_s_n, 0.0])
        u = to_t / n
        tgt_d = tgt + d * np.array([-u[1], u[0]])
        rel = self._rotate(tgt_d - pos, ego.heading)
        alpha = float(np.arctan2(rel[1], rel[0]))
        ld = float(np.linalg.norm(tgt_d - pos))
        wb = float(getattr(ego, "wheelbase", ego.LENGTH / 2.0))
        delta = float(np.arctan2(2.0 * wb * np.sin(alpha), ld))
        steer = (ec.steering_range[1] - ec.steering_range[0]) / 2.0
        return np.array([a_s_n,
                         float(np.clip(delta / steer, -1.0, 1.0))])

    def _curve_v_star(self) -> float:
        rc = self.cfg.reward
        if not self.cfg.curve_v:
            return rc.v_star
        ego = self.vehicle
        v_cap = rc.v_star
        route = getattr(ego, "route", None) or [ego.lane_index]
        dist = 0.0
        for lane_index in route:
            lane = self.road.network.get_lane(lane_index)
            long, _ = lane.local_coordinates(ego.position)
            if isinstance(lane, CircularLane):
                v_lim = (rc.a_lat_comf * max(lane.radius, 1.0)) ** 0.5
                v_cap = min(v_cap, v_lim)
            if dist + max(lane.length - long, 0.0) > rc.curve_lookahead:
                break
            dist += max(lane.length - long, 0.0)
        return v_cap

    def task_reward(self) -> float:
        rc = self.cfg.reward
        ego = self.vehicle
        v = float(ego.speed)
        long, lat = ego.lane.local_coordinates(ego.position)
        heading_off = ego.lane.local_angle(ego.heading, long)
        v_star = self._curve_v_star() if self.cfg.curve_v else rc.v_star
        r_speed = np.exp(-((v - v_star) ** 2) / (2 * rc.sigma_v ** 2))
        r_lane = np.exp(-(lat ** 2) / (2 * rc.sigma_l ** 2))
        r_head = np.exp(-(heading_off ** 2) / (2 * rc.sigma_h ** 2))
        r_slow = float(v < rc.v_min) * (1.0 - v / rc.v_min)
        return (rc.w_v * r_speed + rc.w_l * r_lane + rc.w_h * r_head
                - rc.w_slow * r_slow)

    _EXIT_NODES = ("o0", "o1", "o2", "o3")

    def _on_wrong_exit(self) -> bool:
        to = self.vehicle.lane_index[1]
        return to in self._EXIT_NODES and to != self.config["destination"]

    def _is_terminated(self) -> bool:
        return (
            self.vehicle.crashed
            or self.has_arrived(self.vehicle)
            or (self.config["offroad_terminal"] and not self.vehicle.on_road)
            or (self.cfg.wrong_exit_by_lane and self._on_wrong_exit())
        )

    def episode_outcome(self) -> str:
        if self.vehicle.crashed:
            return "collision"
        if self.has_arrived(self.vehicle):
            if self.vehicle.lane_index[1] == self.config["destination"]:
                return "success"
            return "wrong_exit"
        if self.cfg.wrong_exit_by_lane and self._on_wrong_exit():
            return "wrong_exit"
        if not self.vehicle.on_road:
            return "frozen"
        return "frozen"

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).flatten()
        if self.cfg.arch.variant == "ph":
            action = self._decode_ph(action)
        obs, _, terminated, truncated, info = super().step(action)
        info = dict(info)
        reward = self.task_reward()
        if self.vehicle.crashed:
            reward += self.cfg.reward.r_collision
        elif terminated:
            outcome = self.episode_outcome()
            if outcome == "success":
                reward += self.cfg.reward.r_goal
            elif outcome == "wrong_exit":
                reward += self.cfg.reward.r_wrong_exit
        info["outcome"] = (self.episode_outcome()
                           if (terminated or truncated) else "running")
        info["scene"] = self.scene_state()
        info["task_reward"] = reward
        return self.observe(), float(reward), bool(terminated), \
            bool(truncated), info

    def _plan_ego_route(self):
        ego = self.vehicle
        try:
            path = self.road.network.shortest_path(
                ego.lane_index[1], self.config["destination"])
        except KeyError:
            path = []
        if path:
            ego.route = [ego.lane_index] + [
                (path[i], path[i + 1], None) for i in range(len(path) - 1)]
        else:
            ego.route = [ego.lane_index]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = super().reset(seed=seed, options=options)
        self._plan_ego_route()
        info = dict(info)
        info["outcome"] = "running"
        info["scene"] = self.scene_state()
        return self.observe(), info


def make_env(cfg: Config, seed: int) -> SEM2RLIntersectionEnv:
    env = SEM2RLIntersectionEnv(cfg)
    env.reset(seed=seed)
    return env
