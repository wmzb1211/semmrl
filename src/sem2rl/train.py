"""SEM2RL training loop."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sem2rl.agent import SEM2RLAgent  # noqa: E402
from sem2rl.config import Config  # noqa: E402
from sem2rl.edrd import edrd_redistribute  # noqa: E402
from sem2rl.env import SEM2RLIntersectionEnv  # noqa: E402
from sem2rl.evaluate import evaluate  # noqa: E402
from sem2rl.replay import PrioritizedReplayBuffer  # noqa: E402
from sem2rl.scene_graph import SceneRisk  # noqa: E402


def run_id(cfg: Config) -> str:
    tag = cfg.arch.variant
    for code, flag in (("wx", cfg.wrong_exit_by_lane),
                       ("cv", cfg.curve_v)):
        if flag:
            tag += code
    ec = cfg.env
    if ec.initial_vehicle_count != 10 or ec.spawn_probability != 0.6:
        tag += f"d{ec.initial_vehicle_count}"
    return (f"{cfg.env.task}{tag}_seed{cfg.train.seed}_"
            f"{int(cfg.train.steps / 1000)}k_{time.strftime('%Y%m%d-%H%M%S')}")


def train(cfg: Config, out_dir: Path, device: str = "cpu",
          resume_from: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(cfg.snapshot(), indent=2, ensure_ascii=False))

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    rng = np.random.default_rng(cfg.train.seed)

    env = SEM2RLIntersectionEnv(cfg)
    agent = SEM2RLAgent(cfg, obs_dim=cfg.env.obs_dim, device=device)
    buffer = PrioritizedReplayBuffer(
        capacity=cfg.sac.buffer_size, eps=cfg.sem2rl.per_eps,
        alpha=cfg.sem2rl.per_alpha, beta0=cfg.sem2rl.per_beta0)
    risk = SceneRisk(cfg.graph)

    ep_count, step = 0, 0
    t0 = time.time()
    stats = dict(episodes=0, success=0, collision=0, frozen=0, wrong_exit=0,
                 ep_rewards=[], edrd_triggers=0)
    last_ckpt = None
    last_probe = -1

    if resume_from is not None:
        state = torch.load(resume_from, map_location="cpu",
                           weights_only=False)
        agent.actor.load_state_dict(state["agent"]["actor"])
        agent.critic.load_state_dict(state["agent"]["critic"])
        agent.critic_target.load_state_dict(state["agent"]["critic_target"])
        with torch.no_grad():
            agent.log_alpha.copy_(state["agent"]["log_alpha"].to(agent.device))
        agent._step_count = state["agent"]["step_count"]
        agent.actor_opt.load_state_dict(state["opt"]["actor"])
        agent.critic_opt.load_state_dict(state["opt"]["critic"])
        agent.alpha_opt.load_state_dict(state["opt"]["alpha"])
        buffer = state["buffer"]
        step = state["step"]
        ep_count = state["ep_count"]
        last_probe = state["last_probe"]
        stats = state["stats"]
        stats.setdefault("wrong_exit", 0)
        np.random.set_state(state["np_state"])
        rng.bit_generator.state = state["rng_state"]
        torch.set_rng_state(state["torch_state"])
        t0 = time.time() - state["elapsed_s"]
        print(f"[train] resumed from {resume_from} at step {step} "
              f"(episode {ep_count}, {len(buffer)} transitions)")

    obs, _ = env.reset(seed=(cfg.train.seed * 10_000 + ep_count)
                      if resume_from is not None else cfg.train.seed)

    log_path = out_dir / "train_log.csv"
    log_f = open(log_path, "a" if log_path.exists() else "w", newline="")
    logger = csv.writer(log_f)
    if log_f.tell() == 0:
        logger.writerow(["episode", "step", "episode_reward", "episode_len",
                         "outcome", "r_macro_mean", "r_micro_mean",
                         "h_global_mean", "h_ego_mean", "alpha", "q_mean",
                         "critic_loss", "edrd_applied", "wall_time_s"])

    episode = []

    def probe_eval() -> dict:
        return evaluate(env, agent,
                        episodes=cfg.train.eval_episodes_during_training,
                        deterministic=True)

    while step < cfg.train.steps:
        scene_t = env.scene_state()
        h_global_t = risk.h_global(scene_t)
        r_macro_t = risk.r_macro_from_h(h_global_t)
        h_ego_star_t = risk.h_ego_star(scene_t)

        if step < cfg.train.warmup_steps:
            action = rng.uniform(-1.0, 1.0, size=cfg.sac.action_dim)
        else:
            action = agent.act(obs)

        next_obs, task_reward, terminated, truncated, info = env.step(action)
        step += 1

        scene_t1 = info["scene"]
        h_ego_star_t1 = risk.h_ego_star(scene_t1)
        r_micro_t = abs(h_ego_star_t1 - h_ego_star_t)

        shaped = (task_reward
                  - cfg.sem2rl.lam
                  * (1.0 - r_macro_t) ** cfg.sem2rl.beta_exp
                  * r_micro_t)

        outcome = info["outcome"]
        done = terminated or truncated
        done_mdp = bool(terminated)

        data_idx = buffer.pos
        buffer.push(obs=obs, action=action, reward=shaped,
                    next_obs=next_obs, done=done_mdp, r_macro=r_macro_t,
                    h_ego_star=h_ego_star_t)
        episode.append(dict(data_idx=data_idx, reward=shaped,
                            r_macro=r_macro_t, h_global=h_global_t,
                            h_star_t=h_ego_star_t, h_star_t1=h_ego_star_t1))

        if step >= cfg.train.warmup_steps \
                and len(buffer) >= cfg.sac.batch_size:
            log_stats = agent.update(buffer)
        else:
            log_stats = dict(critic_loss=float("nan"),
                            alpha=agent.alpha, q_mean=float("nan"))

        edrd_applied = 0
        if outcome == "collision" and len(episode) >= 2:
            delta = edrd_redistribute(
                episode, None, r_crash=cfg.reward.r_collision,
                K=cfg.sem2rl.backtracking_window,
                eps_z=cfg.sem2rl.eps_z,
                buffer_capacity=cfg.sac.buffer_size)
            if delta.applied:
                buffer.edrd_rewrite(delta.window_data_idxs,
                                    delta.new_rewards, delta.w_ts)
                edrd_applied = 1
                stats["edrd_triggers"] += 1

        if done:
            ep_count += 1
            stats["episodes"] += 1
            ep_reward = sum(rec["reward"] for rec in episode)
            stats["ep_rewards"].append(ep_reward)
            if outcome == "success":
                stats["success"] += 1
            elif outcome == "collision":
                stats["collision"] += 1
            elif outcome == "wrong_exit":
                stats["wrong_exit"] += 1
            else:
                stats["frozen"] += 1
            r_macro_mean = float(np.mean([r["r_macro"] for r in episode]))
            r_micro_mean = float(
                np.mean([abs(r["h_star_t1"] - r["h_star_t"]) for r in episode]))
            h_g_mean = float(np.mean([r["h_global"] for r in episode]))
            h_e_mean = float(np.mean([r["h_star_t"] for r in episode]))
            if ep_count % cfg.train.log_every_episodes == 0:
                logger.writerow([
                    ep_count, step, f"{ep_reward:.2f}", len(episode), outcome,
                    f"{r_macro_mean:.4f}", f"{r_micro_mean:.4f}",
                    f"{h_g_mean:.4f}", f"{h_e_mean:.4f}",
                    f"{log_stats['alpha']:.4f}", f"{log_stats['q_mean']:.2f}",
                    f"{log_stats['critic_loss']:.4f}", edrd_applied,
                    f"{time.time() - t0:.0f}"])
                log_f.flush()
            episode = []
            obs, _ = env.reset(seed=cfg.train.seed * 10_000 + ep_count)
        else:
            obs = next_obs

        if step - last_probe >= cfg.train.eval_interval_steps \
                and step >= cfg.train.warmup_steps + cfg.sac.batch_size:
            last_probe = step
            probe = probe_eval()
            with open(out_dir / "probe_evals.csv", "a", newline="") as pf:
                pw = csv.writer(pf)
                if pf.tell() == 0:
                    pw.writerow(["step", "episodes", "success", "collision",
                                 "frozen", "mean_reward", "mean_speed",
                                 "wall_time_s"])
                pw.writerow([step, probe["episodes"], probe["success"],
                             probe["collision"], probe["frozen"],
                             f"{probe['mean_episode_reward']:.2f}",
                             f"{probe['mean_episode_speed']:.2f}",
                             f"{time.time() - t0:.0f}"])

        if step % cfg.train.checkpoint_every_steps == 0 \
                or step == cfg.train.steps:
            ck = out_dir / f"ckpt_{step}.pt"
            agent.save(str(ck))
            last_ckpt = ck
            st = out_dir / f"state_{step}.pt"
            tmp = st.with_suffix(".pt.tmp")
            torch.save(
                dict(agent=dict(actor=agent.actor.state_dict(),
                                critic=agent.critic.state_dict(),
                                critic_target=agent.critic_target.state_dict(),
                                log_alpha=agent.log_alpha.detach().cpu(),
                                step_count=agent._step_count),
                     opt=dict(actor=agent.actor_opt.state_dict(),
                              critic=agent.critic_opt.state_dict(),
                              alpha=agent.alpha_opt.state_dict()),
                     buffer=buffer,
                     step=step, ep_count=ep_count, last_probe=last_probe,
                     stats=stats, elapsed_s=time.time() - t0,
                     np_state=np.random.get_state(),
                     rng_state=rng.bit_generator.state,
                     torch_state=torch.get_rng_state()),
                tmp)
            tmp.replace(st)

    log_f.close()

    summary = dict(
        run_id=out_dir.name,
        task=cfg.env.task,
        seed=cfg.train.seed,
        steps=step,
        episodes=stats["episodes"],
        success=stats["success"],
        collision=stats["collision"],
        frozen=stats["frozen"],
        wrong_exit=stats["wrong_exit"],
        edrd_triggers=stats["edrd_triggers"],
        success_rate=100.0 * stats["success"] / max(1, stats["episodes"]),
        collision_rate=100.0 * stats["collision"] / max(1, stats["episodes"]),
        frozen_rate=100.0 * stats["frozen"] / max(1, stats["episodes"]),
        wrong_exit_rate=100.0 * stats["wrong_exit"]
        / max(1, stats["episodes"]),
        mean_episode_reward=float(np.mean(stats["ep_rewards"]))
        if stats["ep_rewards"] else None,
        wall_time_s=time.time() - t0,
        last_checkpoint=str(last_ckpt),
        resumed_from=str(resume_from) if resume_from is not None else None,
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["lt", "gs", "rt"], required=True)
    ap.add_argument("--variant", choices=["", "ph"], default="")
    ap.add_argument("--fixes", default="")
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--npc-count", type=int, default=None)
    ap.add_argument("--spawn-prob", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    cfg = Config.make(args.task, variant=args.variant)
    for f in (t.strip() for t in args.fixes.split(",")):
        if f == "wx":
            cfg.wrong_exit_by_lane = True
        elif f == "cv":
            cfg.curve_v = True
        elif f:
            raise SystemExit(f"unknown fix '{f}' (expected wx / cv)")
    cfg.train.steps = args.steps
    cfg.train.seed = args.seed
    if args.warmup is not None:
        cfg.train.warmup_steps = args.warmup
    if args.npc_count is not None:
        cfg.env.initial_vehicle_count = args.npc_count
    if args.spawn_prob is not None:
        cfg.env.spawn_probability = args.spawn_prob

    root = Path(__file__).resolve().parents[2]
    resume = Path(args.resume) if args.resume else None
    if args.out:
        out = Path(args.out)
    elif resume is not None:
        out = resume.parent
    else:
        out = root / "records" / "runs" / run_id(cfg)
    print(f"[train] task={cfg.env.task} seed={cfg.train.seed} "
          f"steps={cfg.train.steps} -> {out}"
          + (f" (resume {resume})" if resume else ""))
    summary = train(cfg, out, device=args.device, resume_from=resume)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
