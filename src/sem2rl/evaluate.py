"""Evaluation: SR / CR / FR / AER / AEV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sem2rl.agent import SEM2RLAgent  # noqa: E402
from sem2rl.config import Config  # noqa: E402
from sem2rl.env import SEM2RLIntersectionEnv  # noqa: E402


def evaluate(env: SEM2RLIntersectionEnv, agent: SEM2RLAgent | None,
             episodes: int = 200, deterministic: bool = True,
             seed: int = 12345) -> dict:
    outcomes = {"success": 0, "collision": 0, "frozen": 0, "wrong_exit": 0}
    ep_rewards, ep_speeds = [], []
    for k in range(episodes):
        obs, info = env.reset(seed=seed + k)
        total_r, steps, speed_sum = 0.0, 0, 0.0
        done = False
        while not done:
            if agent is None:
                action = np.zeros(env.cfg.sac.action_dim)
            else:
                action = agent.act(obs, deterministic=deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            steps += 1
            speed_sum += float(env.vehicle.speed)
            done = terminated or truncated
        outcomes[info["outcome"]] += 1
        ep_rewards.append(total_r)
        ep_speeds.append(speed_sum / max(steps, 1))
    n = max(1, episodes)
    return dict(
        episodes=episodes,
        success=outcomes["success"],
        collision=outcomes["collision"],
        frozen=outcomes["frozen"],
        wrong_exit=outcomes["wrong_exit"],
        success_rate=100.0 * outcomes["success"] / n,
        collision_rate=100.0 * outcomes["collision"] / n,
        frozen_rate=100.0 * outcomes["frozen"] / n,
        wrong_exit_rate=100.0 * outcomes["wrong_exit"] / n,
        mean_episode_reward=float(np.mean(ep_rewards)),
        mean_episode_speed=float(np.mean(ep_speeds)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["lt", "gs", "rt"], required=True)
    ap.add_argument("--variant", choices=["", "ph"], default="")
    ap.add_argument("--fixes", default="")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--npc-count", type=int, default=None)
    ap.add_argument("--spawn-prob", type=float, default=None)
    args = ap.parse_args()

    cfg = Config.make(args.task, variant=args.variant)
    for f in (t.strip() for t in args.fixes.split(",")):
        if f == "wx":
            cfg.wrong_exit_by_lane = True
        elif f == "cv":
            cfg.curve_v = True
        elif f:
            raise SystemExit(f"unknown fix '{f}' (expected wx / cv)")
    if args.npc_count is not None:
        cfg.env.initial_vehicle_count = args.npc_count
    if args.spawn_prob is not None:
        cfg.env.spawn_probability = args.spawn_prob
    env = SEM2RLIntersectionEnv(cfg)
    env.reset(seed=args.seed)
    agent = SEM2RLAgent(cfg, obs_dim=cfg.env.obs_dim)
    agent.load(args.ckpt)

    res = evaluate(env, agent, episodes=args.episodes,
                   deterministic=not args.stochastic, seed=args.seed)
    res["task"] = args.task
    res["ckpt"] = args.ckpt
    res["npc_count"] = cfg.env.initial_vehicle_count
    res["spawn_prob"] = cfg.env.spawn_probability
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
