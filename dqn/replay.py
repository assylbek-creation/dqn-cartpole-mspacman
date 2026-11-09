"""Replay buffer that stores every observation frame once and rebuilds stacked states on sampling.

Layout (circular, capacity N slots). Slot i holds one frame. When the agent acts in the state whose
newest frame is in slot i, the transition (action, reward, terminated) is written to slot i and the
next frame goes to slot i+1. A new episode starts in its own slot (``first[i] = True``); the final
frame of an episode occupies one slot that is never sampled as a transition start (``valid = False``)
but is used as the next state of the last transition. This handles termination and truncation the same
way: the next state is always stored, and only ``terminated`` decides whether it is bootstrapped.

A stacked state with history h for slot j is frames (j-h+1, ..., j); walking backwards stops at the first
slot of the episode, whose frame is repeated (same convention as ``FrameStack`` at reset).

Edge cases handled (see report, section "Edge cases"):
  * stacks never mix two episodes (repeat the first frame instead);
  * the slot being written (newest) is never sampled: its next frame does not exist yet;
  * once the buffer wraps, the h-1 oldest slots are not sampled because their history was overwritten,
    and the slot before the write pointer is not sampled because its successor was overwritten;
  * the episode's final frame is stored, so time-limit truncations can bootstrap from it.
"""
import numpy as np


class FrameReplayBuffer:
    def __init__(self, capacity, frame_shape, frame_dtype, history=1, seed=0):
        self.N = int(capacity)
        self.h = int(history)
        self.frames = np.zeros((self.N, *frame_shape), dtype=frame_dtype)
        self.actions = np.zeros(self.N, dtype=np.int64)
        self.rewards = np.zeros(self.N, dtype=np.float32)
        self.terminated = np.zeros(self.N, dtype=np.bool_)
        self.first = np.zeros(self.N, dtype=np.bool_)
        self.valid = np.zeros(self.N, dtype=np.bool_)
        self.birth = np.zeros(self.N, dtype=np.int64)    # global step at which the transition was added
        self.ptr = 0          # next slot to write
        self.size = 0         # number of written slots (<= N)
        self.n_valid = 0
        self.rng = np.random.default_rng(seed)
        self._last = -1       # slot of the current state's newest frame

    # ----------------------------------------------------------------- writing
    def _write_frame(self, frame, first):
        i = self.ptr
        if self.valid[i]:
            self.n_valid -= 1
        self.frames[i] = frame
        self.first[i] = first
        self.valid[i] = False
        self.terminated[i] = False
        self.ptr = (i + 1) % self.N
        self.size = min(self.size + 1, self.N)
        self._last = i

    def start_episode(self, frame):
        """Store the first frame of a new episode."""
        self._write_frame(frame, True)

    def add(self, action, reward, terminated, next_frame, step=0):
        """Transition from the current state (newest frame in the last written slot) to next_frame."""
        i = self._last
        assert i >= 0, "call start_episode first"
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminated[i] = terminated
        self.birth[i] = step
        self._write_frame(next_frame, False)
        self.valid[i] = True
        self.n_valid += 1

    # ---------------------------------------------------------------- reading
    def stack(self, idx):
        """Stacked states (len(idx), h, *frame_shape) whose newest frames are the slots idx."""
        idx = np.asarray(idx)
        slots = np.empty((len(idx), self.h), dtype=np.int64)
        cur = idx.copy()
        slots[:, -1] = cur
        blocked = self.first[cur].copy()
        for k in range(self.h - 2, -1, -1):
            cur = np.where(blocked, cur, (cur - 1) % self.N)
            slots[:, k] = cur
            blocked |= self.first[cur]
        return self.frames[slots]

    def sampleable(self, idx):
        """Mask of slots that may be sampled as transition starts."""
        idx = np.asarray(idx)
        d = (idx - self.ptr) % self.N
        ok = self.valid[idx] & (d != self.N - 1)
        if self.size == self.N:      # wrapped: drop slots whose history or successor was overwritten
            ok &= d > self.h - 2
        return ok

    def sample_indices(self, batch):
        out = np.empty(batch, dtype=np.int64)
        filled, tries = 0, 0
        while filled < batch:
            tries += 1
            if tries > 1000:
                raise RuntimeError("no sampleable transitions in the replay buffer")
            cand = self.rng.integers(0, self.size, size=2 * (batch - filled))
            cand = cand[self.sampleable(cand)][: batch - filled]
            out[filled:filled + len(cand)] = cand
            filled += len(cand)
        return out

    def sample(self, batch):
        idx = self.sample_indices(batch)
        nxt = (idx + 1) % self.N
        return dict(idx=idx, obs=self.stack(idx), act=self.actions[idx], rew=self.rewards[idx],
                    next_obs=self.stack(nxt), terminated=self.terminated[idx])

    def __len__(self):
        return self.n_valid
