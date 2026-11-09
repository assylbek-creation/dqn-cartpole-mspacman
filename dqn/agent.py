"""DQN agent: online network, target network, TD update (Huber or MSE), optional Double DQN."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Q-network for vector states (CartPole). Input (B, 1, d) -> (B, n_actions)."""

    def __init__(self, in_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        layers, d = [], in_dim
        for hdim in hidden:
            layers += [nn.Linear(d, hdim), nn.ReLU()]
            d = hdim
        layers.append(nn.Linear(d, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1).float())


class NatureCNN(nn.Module):
    """Q-network for MsPacman: Mnih et al. (2015) architecture on (B, 4, 88, 80) int8 frames."""

    def __init__(self, in_ch, n_actions, frame_hw=(88, 80)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch, *frame_hw)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, 512), nn.ReLU(), nn.Linear(512, n_actions))

    def forward(self, x):
        # int8 in [-128, 127] -> float in [-1, 1)
        return self.head(self.conv(x.float() / 128.0))


def piecewise(points):
    """Piecewise-linear schedule from [(step, value), ...]; constant after the last point."""
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    return lambda t: float(np.interp(t, xs, ys))


def parse_schedule(text):
    """'0:1.0,10000:0.05' -> piecewise schedule."""
    pts = [tuple(float(v) for v in item.split(":")) for item in text.split(",")]
    return piecewise(pts)


class DQNAgent:
    def __init__(self, net, n_actions, gamma, lr, device, loss="huber", double=False,
                 use_target=True, grad_clip=10.0, adam_eps=1e-8):
        self.q = net.to(device)
        self.target = copy.deepcopy(self.q) if use_target else self.q
        if use_target:
            for p in self.target.parameters():
                p.requires_grad_(False)
        self.n_actions = n_actions
        self.gamma = gamma
        self.device = device
        self.loss = loss
        self.double = double
        self.use_target = use_target
        self.grad_clip = grad_clip
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr, eps=adam_eps)
        self.n_updates = 0

    def set_lr(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def to_tensor(self, x):
        return torch.as_tensor(np.asarray(x), device=self.device)

    @torch.no_grad()
    def q_values(self, states):
        """states: array (B, h, ...) -> numpy (B, n_actions)."""
        return self.q(self.to_tensor(states)).float().cpu().numpy()

    def td_target(self, rew, next_obs, terminated):
        """y = r + gamma * (1 - terminated) * Q_target(s', argmax). Truncated transitions bootstrap."""
        with torch.no_grad():
            q_next_t = self.target(next_obs)
            if self.double:
                a_star = self.q(next_obs).argmax(1, keepdim=True)
                q_next = q_next_t.gather(1, a_star).squeeze(1)
            else:
                q_next = q_next_t.max(1).values
            return rew + self.gamma * (1.0 - terminated) * q_next

    def update(self, batch):
        obs = self.to_tensor(batch["obs"])
        next_obs = self.to_tensor(batch["next_obs"])
        act = self.to_tensor(batch["act"]).long()
        rew = self.to_tensor(batch["rew"]).float()
        term = self.to_tensor(batch["terminated"]).float()
        y = self.td_target(rew, next_obs, term)
        q_sa = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        if self.loss == "huber":
            loss = F.smooth_l1_loss(q_sa, y)
        else:
            loss = F.mse_loss(q_sa, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip:
            nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        self.n_updates += 1
        return float(loss.item()), float(q_sa.mean().item()), (y - q_sa).detach()

    def sync_target(self, tau=1.0):
        if not self.use_target:
            return
        if tau >= 1.0:
            self.target.load_state_dict(self.q.state_dict())
        else:
            with torch.no_grad():
                for pt, p in zip(self.target.parameters(), self.q.parameters()):
                    pt.mul_(1 - tau).add_(p, alpha=tau)


def build_net(game, n_actions, hidden=(128, 128)):
    if game == "cartpole":
        return MLP(4, n_actions, hidden)
    return NatureCNN(4, n_actions)
