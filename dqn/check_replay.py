"""Edge-case check of the frame replay buffer against a brute-force reference.

Simulates many short episodes (random lengths 1..12, some terminated, some truncated) through a small
circular buffer (capacity 37, history 4) so that wrap-around and episode boundaries happen constantly.
Every frame is a unique integer (episode id * 1000 + t), so each sampled stacked state can be compared
exactly with the stack built from the true episode history (first frame repeated at the start).

    python dqn/check_replay.py        # prints the number of checked samples and the failure count;
                                      # then runs two broken buffers (mutants) that must be detected
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dqn.replay import FrameReplayBuffer  # noqa: E402


def reference_stack(history, t, h):
    """Stack of the true episode history ending at time t (first frame repeated)."""
    return np.array([history[max(t - k, 0)] for k in range(h - 1, -1, -1)])


def main(capacity=37, h=4, n_episodes=3000, seed=0):
    rng = np.random.default_rng(seed)
    buf = FrameReplayBuffer(capacity, (1,), np.int64, history=h, seed=seed)
    truth = {}     # slot -> (episode frames, t) for the state stored in that slot, and transition info
    checked = fails = 0
    n_term = n_trunc = 0
    step = 0
    for e in range(n_episodes):
        T = int(rng.integers(1, 13))
        terminated_end = rng.random() < 0.5
        frames = [e * 1000 + t for t in range(T + 1)]
        slot_of = {}
        buf.start_episode(np.array([frames[0]]))
        slot_of[0] = buf._last
        truth[buf._last] = None
        for t in range(T):
            term = terminated_end and t == T - 1
            buf.add(t % 3, float(frames[t]), term, np.array([frames[t + 1]]), step)
            step += 1
            truth[slot_of[t]] = (frames, t, term)
            slot_of[t + 1] = buf._last
            truth[buf._last] = None
        n_term += int(terminated_end)
        n_trunc += int(not terminated_end)
        if buf.n_valid >= 8:
            b = buf.sample(16)
            for k, i in enumerate(b["idx"]):
                fr, t, term = truth[i]
                ok = (np.array_equal(b["obs"][k, :, 0], reference_stack(fr, t, h))
                      and np.array_equal(b["next_obs"][k, :, 0], reference_stack(fr, t + 1, h))
                      and b["rew"][k] == fr[t] and b["terminated"][k] == term)
                checked += 1
                fails += int(not ok)
    print(f"capacity {capacity}, history {h}: {n_episodes} episodes ({n_term} terminated, {n_trunc} truncated), "
          f"{checked} sampled transitions checked, {fails} mismatches")
    return fails


def mutants():
    """Check of the check: two deliberately broken buffers must produce mismatches."""
    orig_ok, orig_stack = FrameReplayBuffer.sampleable, FrameReplayBuffer.stack

    def no_wrap_exclusion(self, idx):        # forget that the oldest slots lost their history
        idx = np.asarray(idx)
        return self.valid[idx] & ((idx - self.ptr) % self.N != self.N - 1)

    def naive_stack(self, idx):              # stacks that cross episode boundaries
        idx = np.asarray(idx)
        return self.frames[(idx[:, None] - np.arange(self.h - 1, -1, -1)[None, :]) % self.N]

    FrameReplayBuffer.sampleable = no_wrap_exclusion
    print("mutant 1 (no wrap-around exclusion):", end=" ")
    m1 = main()
    FrameReplayBuffer.sampleable = orig_ok
    FrameReplayBuffer.stack = naive_stack
    print("mutant 2 (stacks cross episode boundaries):", end=" ")
    m2 = main()
    FrameReplayBuffer.stack = orig_stack
    return m1 > 0 and m2 > 0


if __name__ == "__main__":
    f = main() + main(capacity=50, h=1, seed=1) + main(capacity=1000, h=4, seed=2)
    detected = mutants()
    print("correct buffer: %d mismatches; both mutants detected: %s" % (f, detected))
    sys.exit(1 if f or not detected else 0)
