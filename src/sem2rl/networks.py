"""SEM2RL actor & critic networks."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, query: torch.Tensor | None = None):
        B, T, D = x.shape
        q_in = x if query is None else query.unsqueeze(1)

        def split(t):
            return t.view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)

        qh, kh, vh = split(self.wq(q_in)), split(self.wk(x)), \
            split(self.wv(x))
        att = torch.softmax(
            qh @ kh.transpose(-2, -1) / self.head_dim ** 0.5, dim=-1)
        out = (att @ vh).transpose(1, 2).reshape(B, -1, D)
        return self.proj(out)


class Actor(nn.Module):
    LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0

    def __init__(self, obs_dim: int, n_vehicles: int, feat_dim: int,
                 latent: int = 128, n_heads: int = 4, hidden: int = 64,
                 nav_dim: int = 9):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_vehicles = n_vehicles
        self.frame_dim = n_vehicles * feat_dim + nav_dim
        assert obs_dim == self.frame_dim
        self.token_mlp = MLP(feat_dim, latent, latent)
        self.interaction_attention = MultiHeadAttention(latent, n_heads)
        self.nav_mlp = nn.Sequential(
            nn.Linear(nav_dim, latent), nn.ReLU(),
            nn.Linear(latent, latent))
        self.actor_attention = MultiHeadAttention(latent, n_heads)
        self.steer_branch = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.accel_branch = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def _trunk(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        tokens = obs[:, : (self.n_vehicles * self.feat_dim)].view(
            B, self.n_vehicles, self.feat_dim)
        nav = obs[:, (self.n_vehicles * self.feat_dim):]
        h = self.token_mlp(tokens)
        h = h + self.interaction_attention(h)
        nav_e = self.nav_mlp(nav)
        ctx = self.actor_attention(h, query=nav_e)
        return ctx.mean(dim=1) + nav_e

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self._trunk(obs)
        steer = self.steer_branch(pooled)
        accel = self.accel_branch(pooled)
        log_std = torch.clamp(
            torch.stack([steer[:, 1], accel[:, 1]], dim=-1),
            self.LOG_STD_MIN, self.LOG_STD_MAX)
        mu = torch.stack([accel[:, 0], steer[:, 0]], dim=-1)
        return mu, log_std

    def sample(self, obs: torch.Tensor):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        x = dist.rsample()
        action = torch.tanh(x)
        log_prob = dist.log_prob(x).sum(-1) \
            - torch.log(1 - action.pow(2) + 1e-6).sum(-1)
        return action, log_prob, torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, n_vehicles: int, feat_dim: int,
                 latent: int = 128, n_heads: int = 4,
                 critic_hiddens=(128, 128), nav_dim: int = 9, action_dim=2):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_vehicles = n_vehicles
        self.frame_dim = n_vehicles * feat_dim + nav_dim
        assert obs_dim == self.frame_dim
        self.token_mlp = MLP(feat_dim, latent, latent)
        self.interaction_attention = MultiHeadAttention(latent, n_heads)
        self.nav_mlp = nn.Sequential(
            nn.Linear(nav_dim, latent), nn.ReLU(),
            nn.Linear(latent, latent))
        self.action_mlp = MLP(action_dim, latent, latent)
        state_dim = 2 * latent
        self.w_gamma = nn.Linear(latent, state_dim)
        self.w_beta = nn.Linear(latent, state_dim)
        layers, prev = [], state_dim
        for h in critic_hiddens:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        B = obs.shape[0]
        tokens = obs[:, : (self.n_vehicles * self.feat_dim)].view(
            B, self.n_vehicles, self.feat_dim)
        nav = obs[:, (self.n_vehicles * self.feat_dim):]
        h = self.token_mlp(tokens)
        h = h + self.interaction_attention(h)
        f_s = torch.cat([h.mean(dim=1), self.nav_mlp(nav)], dim=-1)
        a_e = self.action_mlp(action)
        gamma = 1.0 + self.w_gamma(a_e)
        beta = self.w_beta(a_e)
        return self.head(gamma * f_s + beta).squeeze(-1)


class TwinCritic(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.q1 = Critic(**kwargs)
        self.q2 = Critic(**kwargs)

    def forward(self, obs, action):
        return self.q1(obs, action), self.q2(obs, action)
