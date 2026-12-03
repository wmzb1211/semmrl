"""SEM2RL agent: SAC with structural-entropy risk guidance."""
from __future__ import annotations

import numpy as np
import torch
import torch.optim as optim

from .config import Config
from .networks import Actor, TwinCritic
from .replay import PrioritizedReplayBuffer


class SEM2RLAgent:
    def __init__(self, cfg: Config, obs_dim: int, device: str = "cpu"):
        self.cfg = cfg
        sc = cfg.sac
        self.device = torch.device(device)
        nv = cfg.env.n_neighbors + 1

        actor_kw = dict(obs_dim=obs_dim, n_vehicles=nv,
                        feat_dim=cfg.env.ego_feature_dim, latent=sc.hidden_latent,
                        n_heads=sc.n_heads, hidden=sc.actor_hidden,
                        nav_dim=cfg.env.nav_dim)
        critic_kw = dict(obs_dim=obs_dim, n_vehicles=nv,
                         feat_dim=cfg.env.ego_feature_dim,
                         latent=sc.hidden_latent, n_heads=sc.n_heads,
                         critic_hiddens=tuple(sc.critic_hiddens),
                         nav_dim=cfg.env.nav_dim, action_dim=sc.action_dim)

        self.actor = Actor(**actor_kw).to(self.device)
        self.critic = TwinCritic(**critic_kw).to(self.device)
        self.critic_target = TwinCritic(**critic_kw).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=sc.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=sc.critic_lr)
        self.total_steps = cfg.train.steps
        self._step_count = 0

        self.log_alpha = torch.tensor(
            float(np.log(sc.initial_alpha)),
            device=self.device, requires_grad=True)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=sc.actor_lr)

        self.rho = cfg.sem2rl.rho
        self.omega = cfg.sem2rl.omega
        self.action_dim = sc.action_dim

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().detach())

    def _anneal_lr(self):
        t = min(1.0, self._step_count / max(1, self.total_steps))
        sc = self.cfg.sac
        actor_lr = sc.actor_lr + 0.5 * (sc.actor_lr_end - sc.actor_lr) \
            * (1 - np.cos(np.pi * t))
        critic_lr = sc.critic_lr + 0.5 * (sc.critic_lr_end - sc.critic_lr) \
            * (1 - np.cos(np.pi * t))
        for g in self.actor_opt.param_groups:
            g["lr"] = actor_lr
        for g in self.alpha_opt.param_groups:
            g["lr"] = actor_lr
        for g in self.critic_opt.param_groups:
            g["lr"] = critic_lr

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        with torch.no_grad():
            mu, log_std = self.actor(o)
            if deterministic:
                a = torch.tanh(mu)
            else:
                dist = torch.distributions.Normal(mu, log_std.exp())
                a = torch.tanh(dist.sample())
        return a.squeeze(0).cpu().numpy()

    def _risk_target_entropy(self, r_macro: torch.Tensor) -> torch.Tensor:
        return -self.action_dim * (1.0 - self.rho * r_macro)

    def update(self, buffer: PrioritizedReplayBuffer) -> dict:
        cfg, sc = self.cfg, self.cfg.sac
        self._step_count += 1
        self._anneal_lr()

        batch, leaf_idxes, isw = buffer.sample(sc.batch_size)
        obs = torch.as_tensor(np.stack([b["obs"] for b in batch]),
                              dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(
            np.stack([b["action"] for b in batch]), dtype=torch.float32,
            device=self.device)
        rewards = torch.as_tensor([b["reward"] for b in batch],
                                  dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(np.stack([b["next_obs"] for b in batch]),
                                   dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([float(b["done"]) for b in batch],
                                dtype=torch.float32, device=self.device)
        r_macro = torch.as_tensor([b["r_macro"] for b in batch],
                                  dtype=torch.float32, device=self.device)
        w_t = torch.as_tensor([b["w_t"] for b in batch], dtype=torch.float32,
                              device=self.device)
        isw_t = torch.as_tensor(isw, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_a, next_logp, _ = self.actor.sample(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, next_a)
            q_t = torch.min(q1_t, q2_t) - self.log_alpha.exp() * next_logp
            y = rewards + sc.gamma * (1.0 - dones) * q_t
        q1, q2 = self.critic(obs, actions)
        td1 = y - q1
        critic_loss = ((isw_t * td1.pow(2)).mean()
                       + (isw_t * (y - q2).pow(2)).mean()) / 2.0

        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), sc.grad_clip)
        self.critic_opt.step()

        a_new, logp, _ = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, a_new)
        actor_loss = (self.log_alpha.exp().detach() * logp
                      - torch.min(q1_pi, q2_pi)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), sc.grad_clip)
        self.actor_opt.step()

        target_h = self._risk_target_entropy(r_macro)
        alpha_loss = -(self.log_alpha.exp() * (logp.detach() + target_h)
                       ).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(),
                             self.critic_target.parameters()):
                pt.mul_(1 - sc.tau).add_(sc.tau * p)

        td_np = td1.detach().abs().cpu().numpy()
        buffer.update_priorities(leaf_idxes, td_np,
                                 omegas=self.omega * w_t.cpu().numpy())

        with torch.no_grad():
            q_mean = float(q1.mean())
        return dict(critic_loss=float(critic_loss),
                    actor_loss=float(actor_loss),
                    alpha=self.alpha,
                    q_mean=q_mean,
                    td_mean=float(td1.abs().mean()))

    def save(self, path: str):
        torch.save(dict(actor=self.actor.state_dict(),
                        critic=self.critic.state_dict(),
                        critic_target=self.critic_target.state_dict(),
                        log_alpha=self.log_alpha.detach().cpu(),
                        step=self._step_count), path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        self._step_count = ckpt["step"]
