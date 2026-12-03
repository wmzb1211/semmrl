"""Entropy-differential return decomposition (EDRD)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class EDREDelta:
    applied: bool
    window_data_idxs: List[int] | None = None
    new_rewards: List[float] | None = None
    w_ts: List[float] | None = None


def edrd_redistribute(episode, buffer_pos_map, r_crash: float, K: int,
                      eps_z: float, buffer_capacity: int) -> EDREDelta:
    """Rewrite the rewards of a crash episode stored in the replay buffer.

    `episode` records carry: data_idx, reward, r_macro, h_star_t, h_star_t1;
    the last element is the terminal transition.
    """
    n = len(episode)
    if n < 2 or K <= 0:
        return EDREDelta(applied=False)

    T = n - 1
    lo = max(0, T - K)

    cs, ws = [], []
    for t in range(lo, T):
        c = max(0.0, episode[t]["h_star_t"] - episode[t]["h_star_t1"])
        cs.append(c)
        ws.append(c * (1.0 + episode[t]["r_macro"]))

    Z = sum(ws)
    if Z <= eps_z:
        return EDREDelta(applied=False)

    window = episode[lo:T]
    new_rewards = [rec["reward"] + r_crash * (w / Z)
                   for rec, w in zip(window, ws)]
    terminal = episode[T]
    terminal_new_reward = terminal["reward"] - r_crash

    window_data_idxs = [rec["data_idx"] for rec in window]
    new_rewards = new_rewards + [terminal_new_reward]
    w_ts = ws + [0.0]
    return EDREDelta(applied=True,
                     window_data_idxs=window_data_idxs + [terminal["data_idx"]],
                     new_rewards=new_rewards,
                     w_ts=w_ts)
