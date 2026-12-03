"""Sum-tree prioritised experience replay."""
from __future__ import annotations

import numpy as np


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left, right = 2 * idx + 1, 2 * idx + 2
        if right >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority: float):
        idx = self.write + self.capacity - 1
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, priority: float):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s: float):
        leaf = self._retrieve(0, s)
        data_idx = leaf - self.capacity + 1
        return leaf, data_idx, self.tree[leaf]


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, eps: float = 1e-6, alpha: float = 0.6,
                 beta0: float = 0.4, beta_frames: int = 100_000):
        self.capacity = capacity
        self.eps = eps
        self.alpha = alpha
        self.beta0 = beta0
        self.beta_frames = beta_frames
        self.tree = SumTree(capacity)
        self.data = [None] * capacity
        self.pos = 0
        self.size = 0
        self._max_priority = 1.0
        self._frame = 0

    def __len__(self):
        return self.size

    def push(self, obs, action, reward, next_obs, done, r_macro: float,
             h_ego_star: float, w_t: float = 0.0):
        entry = dict(obs=obs, action=action, reward=reward,
                     next_obs=next_obs, done=done, r_macro=r_macro,
                     h_ego_star=h_ego_star, w_t=w_t)
        self.data[self.pos] = entry
        self.tree.add(self._max_priority ** self.alpha)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        self._frame += 1
        beta = min(1.0, self.beta0 + (1.0 - self.beta0) * self._frame
                   / self.beta_frames)
        batch, leaf_idxes, isw = [], [], []
        segment = self.tree.total() / batch_size
        for i in range(batch_size):
            lo, hi = segment * i, segment * (i + 1)
            s = np.random.uniform(lo, hi)
            leaf, data_idx, prio = self.tree.get(s)
            if data_idx >= self.size:
                data_idx = int(np.random.randint(0, self.size))
                prio = self.eps
            batch.append(self.data[data_idx])
            leaf_idxes.append(leaf)
            prob = prio / self.tree.total() + 1e-12
            isw.append((self.size * prob) ** (-beta))
        isw = np.array(isw, dtype=np.float64)
        isw /= isw.max()
        return batch, leaf_idxes, isw

    def update_priorities(self, leaf_idxes, td_errors, omegas=1.0):
        for leaf, td, w in zip(leaf_idxes, td_errors, omegas):
            p = (abs(td) + self.eps) + w
            self.tree.update(leaf, p ** self.alpha)
            self._max_priority = max(self._max_priority, p)

    def edrd_rewrite(self, window_data_idxs, new_rewards, w_ts):
        for idx, r, w in zip(window_data_idxs, new_rewards, w_ts):
            entry = self.data[idx]
            if entry is None:
                continue
            entry["reward"] = r
            entry["w_t"] = w
            p = self.eps + w
            self.tree.update(idx + self.capacity - 1, p ** self.alpha)
            self._max_priority = max(self._max_priority, p)
