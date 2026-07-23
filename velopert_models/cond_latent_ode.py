import torch
import torch.nn as nn
from torchdiffeq import odeint

from .model import SmoothTimeEncoder, TimeEncoder


class CondLatentODEFunc(nn.Module):
    """Generic conditional latent ODE baseline.

    The condition vector is a plain MLP embedding of drug fingerprint and dose,
    then concatenated with latent state and time embedding inside the ODE
    function. This intentionally avoids VeloPert's dose-modulated drug encoder
    and FiLM-style velocity modulation.
    """

    def __init__(self, latent_dim, cond_dim, time_embed_dim=16, max_velocity=10.0):
        super().__init__()
        self.max_velocity = max_velocity
        self.time_encoder = TimeEncoder(embed_dim=time_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + cond_dim + time_embed_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, latent_dim),
        )

    def forward(self, t, z, cond_embed):
        t_embed = self.time_encoder(t.to(z.device)).expand(z.shape[0], -1)
        v = self.net(torch.cat([z, cond_embed, t_embed], dim=-1))
        return torch.tanh(v / self.max_velocity) * self.max_velocity


class CondLatentODE(nn.Module):
    """Conditional LatentODE baseline with the same train/eval interface as VeloPert."""

    def __init__(self, gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128,
                 x0_dim=64, time_embed_dim=16, use_ode=True, dec_time="smooth"):
        super().__init__()
        assert dec_time in ("smooth", "sincos", "none")
        if not use_ode:
            raise ValueError("CondLatentODE is an ODE baseline and requires use_ode=True.")
        self.dec_time = dec_time

        self.encoder = nn.Sequential(
            nn.Linear(gene_num, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, latent_dim),
        )
        self.cond_encoder = nn.Sequential(
            nn.Linear(drug_feat_dim + 1, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, drug_dim),
        )
        self.odefunc = CondLatentODEFunc(latent_dim, drug_dim, time_embed_dim=time_embed_dim)

        time_dim = time_embed_dim
        if dec_time == "smooth":
            self.dec_time_encoder = SmoothTimeEncoder(out_dim=time_embed_dim, hidden=32)
        elif dec_time == "sincos":
            self.dec_time_encoder = TimeEncoder(embed_dim=time_embed_dim)
        else:
            time_dim = 0

        self.x0_projector = nn.Sequential(
            nn.Linear(gene_num, x0_dim),
            nn.LayerNorm(x0_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + x0_dim + time_dim, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, gene_num),
        )

    def forward(self, x0, drug_feat, dose, t, return_path=False):
        z0 = self.encoder(x0)
        cond_embed = self.cond_encoder(torch.cat([drug_feat, dose], dim=-1))

        def odefunc_wrapped(tau, z):
            return self.odefunc(tau, z, cond_embed)

        t_max = t.max().item()
        t_eval = torch.cat([torch.tensor([0.0], device=x0.device), t.flatten()]).unique().sort()[0]
        if self.training:
            t_extra = torch.linspace(0, t_max, 5).to(x0.device)
            t_eval = torch.cat([t_eval, t_extra]).unique().sort()[0]

        zt_all = odeint(odefunc_wrapped, z0, t_eval, method="rk4", options={"step_size": 0.1})
        idx_t = torch.searchsorted(t_eval, t.flatten())
        z_final = zt_all[idx_t, torch.arange(x0.shape[0]), :]
        v0 = self.odefunc(torch.tensor(0.0).to(x0.device), z0, cond_embed)

        x0_proj = self.x0_projector(x0)
        if self.dec_time == "none":
            dec_in = torch.cat([z_final, x0_proj], dim=-1)
        else:
            t_e = self.dec_time_encoder(t)
            dec_in = torch.cat([z_final, x0_proj, t_e], dim=-1)
        x_pred = self.decoder(dec_in)

        if return_path:
            return x_pred, v0, zt_all, t_eval, cond_embed
        return x_pred, v0, None
