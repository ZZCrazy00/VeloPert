import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import numpy as np

class TimeEncoder(nn.Module):
    """
    Encodes scalar time t using log-transform and sine/cosine basis functions.
    This helps the ODE capture different scales of dynamics (e.g., fast early response).
    """
    def __init__(self, embed_dim=16):
        super().__init__()
        self.embed_dim = embed_dim
        # Frequencies for sine/cosine basis
        self.frequencies = nn.Parameter(torch.pow(2.0, torch.arange(embed_dim // 2).float()), requires_grad=False)

    def forward(self, t):
        # t is a scalar or [batch, 1]
        t = t.view(-1, 1)
        # Log transform to handle "early fast, late slow" dynamics
        t_log = torch.log1p(t)
        
        # Sine and Cosine mappings
        args = t_log * self.frequencies * np.pi
        t_embed = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return t_embed

class ModulatedLinear(nn.Module):
    def __init__(self, in_features, out_features, cond_dim):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.modulation = nn.Linear(cond_dim, out_features * 2)
        
    def forward(self, x, cond):
        out = self.linear(x)
        mod = self.modulation(cond)
        gamma, beta = torch.chunk(mod, 2, dim=-1)
        return out * (1 + torch.tanh(gamma)) + beta

class ODEFunc(nn.Module):
    def __init__(self, latent_dim, drug_dim, time_embed_dim=16, max_velocity=10.0):
        super(ODEFunc, self).__init__()
        self.max_velocity = max_velocity
        self.time_encoder = TimeEncoder(embed_dim=time_embed_dim)
        
        # Cell intrinsic dynamics depends on latent z and encoded time t
        self.cell_net = nn.Sequential(
            nn.Linear(latent_dim + time_embed_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, latent_dim)
        )
        self.modulation = nn.Linear(drug_dim, latent_dim * 2)

    def forward(self, t, z, drug_embed):
        # 1. Encode Time
        t_embed = self.time_encoder(t.to(z.device)).expand(z.shape[0], -1)
        
        # 2. Dynamics with Time Context
        v = self.cell_net(torch.cat([z, t_embed], dim=-1))
        
        # 3. Drug Modulation
        mod = self.modulation(drug_embed)
        gamma, beta = torch.chunk(mod, 2, dim=-1)
        v_mod = v * (1 + torch.tanh(gamma)) + beta
        
        return torch.tanh(v_mod / self.max_velocity) * self.max_velocity

class ModulatedDrugEncoder(nn.Module):
    def __init__(self, drug_feat_dim, drug_dim, cond_dim=1):
        super().__init__()
        self.layer1 = ModulatedLinear(drug_feat_dim, 512, cond_dim)
        self.layer2 = ModulatedLinear(512, drug_dim, cond_dim)
        
    def forward(self, drug_feat, dose):
        x = F.relu(self.layer1(drug_feat, dose))
        return self.layer2(x, dose)

class SmoothTimeEncoder(nn.Module):
    """Tiny MLP: scalar t -> smooth low-dim embedding.

    A ReLU MLP is C^0 smooth in t, so the decoder gets a smooth time signal
    and stays well-behaved at time points between the observed anchors
    (a high-frequency sin/cos encoder memorized the few anchor times and
    produced oscillating predictions in between).
    """
    def __init__(self, out_dim=16, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, t):
        return self.net(t.view(-1, 1))


class VeloPert(nn.Module):
    """VeloPert.

    Ablation knobs (all default to the full model, so existing checkpoints
    load unchanged):
      - use_ode=True            : if False, replace the Neural ODE with a
                                  direct learned latent map (z0,drug,t)->z
                                  to isolate the ODE's contribution.
      - dec_time='smooth'       : decoder time path. 'smooth' = learnable
                                  SmoothTimeEncoder (final model); 'sincos' =
                                  the high-frequency TimeEncoder (the v1
                                  oscillation failure mode); 'none' = no time
                                  signal to the decoder.
    """
    def __init__(self, gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128,
                 x0_dim=64, time_embed_dim=16, use_ode=True, dec_time="smooth"):
        super().__init__()
        assert dec_time in ("smooth", "sincos", "none")
        self.use_ode = use_ode
        self.dec_time = dec_time

        self.encoder = nn.Sequential(
            nn.Linear(gene_num, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, latent_dim),
        )
        self.drug_encoder = ModulatedDrugEncoder(drug_feat_dim, drug_dim, cond_dim=1)
        self.odefunc = ODEFunc(latent_dim, drug_dim, time_embed_dim=time_embed_dim)

        # Ablation: direct latent map replacing ODE integration.
        if not use_ode:
            self.latent_step = nn.Sequential(
                nn.Linear(latent_dim + drug_dim + 1, 512),
                nn.LayerNorm(512), nn.ELU(),
                nn.Linear(512, latent_dim),
            )

        # Decoder time path.
        time_dim = time_embed_dim
        if dec_time == "smooth":
            self.dec_time_encoder = SmoothTimeEncoder(out_dim=time_embed_dim, hidden=32)
        elif dec_time == "sincos":
            self.dec_time_encoder = TimeEncoder(embed_dim=time_embed_dim)
        else:  # "none"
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
        drug_embed = self.drug_encoder(drug_feat, dose)

        if self.use_ode:
            def odefunc_wrapped(tau, z):
                return self.odefunc(tau, z, drug_embed)

            t_max = t.max().item()
            t_eval = torch.cat([torch.tensor([0.0], device=x0.device), t.flatten()]).unique().sort()[0]
            if self.training:
                t_extra = torch.linspace(0, t_max, 5).to(x0.device)
                t_eval = torch.cat([t_eval, t_extra]).unique().sort()[0]

            zt_all = odeint(odefunc_wrapped, z0, t_eval, method="rk4", options={"step_size": 0.1})
            idx_t = torch.searchsorted(t_eval, t.flatten())
            z_final = zt_all[idx_t, torch.arange(x0.shape[0]), :]
            v0 = self.odefunc(torch.tensor(0.0).to(x0.device), z0, drug_embed)
        else:
            # Ablation: no ODE — one learned step conditioned on (z0, drug, t).
            z_final = z0 + self.latent_step(torch.cat([z0, drug_embed, t.view(-1, 1)], dim=-1))
            zt_all, t_eval = None, None
            v0 = torch.zeros_like(z0)

        x0_proj = self.x0_projector(x0)
        if self.dec_time == "none":
            dec_in = torch.cat([z_final, x0_proj], dim=-1)
        else:
            t_e = self.dec_time_encoder(t)
            dec_in = torch.cat([z_final, x0_proj, t_e], dim=-1)
        x_pred = self.decoder(dec_in)

        if return_path:
            return x_pred, v0, zt_all, t_eval, drug_embed
        return x_pred, v0, None
