"""Environments: CartPole-v1 and ALE/MsPacman-v5, preprocessing and frame stacking."""
from collections import deque

import gymnasium as gym
import numpy as np

try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:  # CartPole-only installs
    ale_py = None

mspacman_color = 210 + 164 + 74


def preprocess_observation(obs):
    """Preprocessing given in the assignment (verbatim)."""
    img = obs[1:176:2, ::2]  # crop and downsize
    img = img.sum(axis=2)  # to greyscale
    img[img == mspacman_color] = 0  # Improve contrast
    img = (img // 3 - 128).astype(np.int8)  # normalize from -128 to 127
    return img.reshape(88, 80, 1)


def pacman_frame(obs):
    """(88, 80) int8 frame fed to the network (the channel axis is replaced by the frame stack)."""
    return preprocess_observation(obs)[:, :, 0]


class FrameStack:
    """Last h frames; at reset the first frame is repeated (same convention as the replay buffer)."""

    def __init__(self, h):
        self.h = h
        self.q = deque(maxlen=h)

    def reset(self, frame):
        self.q.clear()
        for _ in range(self.h):
            self.q.append(frame)
        return self.state()

    def push(self, frame):
        self.q.append(frame)
        return self.state()

    def state(self):
        return np.stack(self.q, axis=0)


GAMES = {
    "cartpole": dict(env_id="CartPole-v1", history=1, frame_shape=(4,), frame_dtype=np.float32,
                     n_actions=2),
    "mspacman": dict(env_id="ALE/MsPacman-v5", history=4, frame_shape=(88, 80), frame_dtype=np.int8,
                     n_actions=9),
}


def make_env(game, **kwargs):
    env = gym.make(GAMES[game]["env_id"], **kwargs)
    assert env.action_space.n == GAMES[game]["n_actions"], env.action_space
    return env


def to_frame(game, obs):
    if game == "mspacman":
        return pacman_frame(obs)
    return np.asarray(obs, dtype=np.float32)
