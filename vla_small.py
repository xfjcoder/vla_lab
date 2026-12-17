"""A small VLA on frozen features (Stage 2): ResNet-18 image grids + MiniLM instruction embedding + robot state
-> a transformer action expert that generates a chunk of H actions by flow matching (as SmolVLA / π0).

Observation tokens: 16 per camera (the 4 x 4 x 512 grid, projected), 1 state, 1 instruction, through a small
transformer encoder once. Action expert: a transformer decoder over the H noisy action tokens (each plus the
flow time), cross-attending to the encoded observation; output: the velocity at each action token. (A single
transformer over all 44 tokens cost ~5x more per step on this CPU.)
Flow matching: x_tau = (1 - tau) noise + tau action, target velocity = action - noise; sampling integrates from
noise (tau = 0) to tau = 1 in `steps` Euler steps.
"""
import math

import numpy as np
import torch
import torch.nn as nn


class SmallVLA(nn.Module):
    def __init__(self, d=256, layers=4, enc_layers=2, heads=8, H=10, a_dim=7, s_dim=8, img_c=512, n_tok=16,
                 txt_dim=384, use_text=True, dropout=0.1):
        super().__init__()
        self.H, self.a_dim, self.use_text = H, a_dim, use_text
        self.img_proj = nn.Linear(img_c, d)
        if isinstance(n_tok, int):
            self.img_pos = nn.Parameter(torch.randn(2, n_tok, d) * 0.02)      # camera x grid position
        else:                                                                  # a different grid per camera
            self.img_pos = nn.ParameterList([nn.Parameter(torch.randn(n, d) * 0.02) for n in n_tok])
        self.state_proj = nn.Linear(s_dim, d)
        self.txt_proj = nn.Linear(txt_dim, d)
        self.act_proj = nn.Linear(a_dim, d)
        self.act_pos = nn.Parameter(torch.randn(H, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)                 # image, state, text, action
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True,
                                         norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, a_dim))
        self.d = d

    def time_emb(self, tau):
        half = self.d // 2
        f = torch.exp(-math.log(1000.0) * torch.arange(half, device=tau.device) / half)
        a = tau[:, None] * 1000.0 * f[None]
        return self.time_mlp(torch.cat([a.sin(), a.cos()], -1))

    def obs_tokens(self, img, state, txt):
        """img: (B, 2, 512, 4, 4) float; state: (B, 8) normalised; txt: (B, 384)."""
        if isinstance(img, (tuple, list)):                                    # one (B, 512, h, w) grid per camera
            t_img = torch.cat([self.img_proj(g.flatten(2).transpose(1, 2)) + p
                               for g, p in zip(img, self.img_pos)], 1) + self.type_emb[0]
        else:
            g = img.flatten(3).transpose(2, 3)                                # (B, 2, 16, 512)
            t_img = (self.img_proj(g) + self.img_pos).flatten(1, 2) + self.type_emb[0]
        t_s = self.state_proj(state)[:, None] + self.type_emb[1]
        t_txt = self.txt_proj(txt if self.use_text else torch.zeros_like(txt))[:, None] + self.type_emb[2]
        return self.enc(torch.cat([t_img, t_s, t_txt], 1))

    def velocity(self, obs_tok, x, tau):
        t_a = self.act_proj(x) + self.act_pos + self.time_emb(tau)[:, None] + self.type_emb[3]
        return self.out(self.dec(t_a, obs_tok))

    def loss(self, img, state, txt, actions):
        """actions: (B, H, a_dim), normalised."""
        B = actions.shape[0]
        noise = torch.randn_like(actions)
        # tau biased toward the noisy end (as π0: more weight where the prediction is hardest)
        tau = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(actions)
        tau = 1.0 - tau * 0.999
        x = (1 - tau[:, None, None]) * noise + tau[:, None, None] * actions
        v = self.velocity(self.obs_tokens(img, state, txt), x, tau)
        return ((v - (actions - noise)) ** 2).mean()

    @torch.no_grad()
    def sample(self, img, state, txt, steps=10, generator=None):
        B = state.shape[0]
        obs = self.obs_tokens(img, state, txt)
        x = torch.randn(B, self.H, self.a_dim, generator=generator)
        for i in range(steps):
            tau = torch.full((B,), i / steps)
            x = x + self.velocity(obs, x, tau) / steps
        return x


class Norm:
    """Mean / std normalisation for states and actions (the gripper action is +-1: left as is)."""

    def __init__(self, state, action):
        self.s_mu, self.s_sd = state.mean(0), state.std(0) + 1e-6
        self.a_mu, self.a_sd = action.mean(0), action.std(0) + 1e-6
        self.a_mu[-1], self.a_sd[-1] = 0.0, 1.0

    def state(self, s):
        return (s - self.s_mu) / self.s_sd

    def action(self, a):
        return (a - self.a_mu) / self.a_sd

    def unaction(self, a):
        return a * self.a_sd + self.a_mu

    def state_dict(self):
        return {k: np.asarray(v).tolist() for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, d):
        n = cls.__new__(cls)
        for k, v in d.items():
            setattr(n, k, np.asarray(v, np.float32))
        return n
