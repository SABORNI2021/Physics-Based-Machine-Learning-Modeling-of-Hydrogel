"""
Physics-constrained machine learning for the non-linear (Neo-Hookean) response
of bioglass-collagen (BG-COL) composite hydrogels.

Idea
----
Shokrollahi et al. (Appl. Sci. 2022, 12, 10835) trained a CNN to predict the
*linear* properties (E, nu) of BG-COL hydrogels at 20 % strain. Hydrogels are
large-strain, near-incompressible materials, so a linear modulus cannot describe
their stress-stretch curve. Here the network instead predicts the parameter of a
hyperelastic strain-energy function, and stress is obtained from that energy by
automatic differentiation:

    microstructure (phi, r)  --NN-->  mu_eff > 0
    W(lambda) = mu_eff / 2 * (I1 - 3),   I1 = lambda^2 + 2/lambda  (incompressible)
    P(lambda) = dW/dlambda  (autograd)  = mu_eff * (lambda - lambda^-2)

Because the stress is derived from an energy, the model is thermodynamically
consistent, stress-free at lambda = 1, and objective by construction. A plain
"black-box" MLP (phi, r, lambda) -> P is trained on the same data for comparison.

Data
----
No experimental stress-stretch data are used. Ground truth is synthetic:
  * matrix: collagen, E = 3 kPa, nu ~ 0.5  ->  mu_m = E/3 = 1 kPa (paper's AFM value)
  * filler: rigid BG particles, phi = 0.17-0.59, r = 0.5-1.5 um (paper's Table 1)
  * effective shear modulus: Guth-Gold amplification 1 + 2.5 phi + 14.1 phi^2,
    times a mild particle-size (interphase) factor
  * 3 % multiplicative measurement noise
Training uses only lambda in [1.0, 1.2] (the 20 % strain range of the paper);
testing covers compression and large stretch, lambda in [0.7, 2.0].
In a real study the synthetic generator is replaced by Abaqus RVE simulations
with a NEOHOOKE matrix (or by tensile tests), and (phi, r) by microstructure
images fed through a CNN encoder, as in the paper.

Run:  python hydrogel_neohookean_piml.py
"""

import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)
torch.set_default_dtype(torch.float64)

# ------------------------------------------------------------------ data
MU_M = 1.0                    # kPa, collagen matrix shear modulus (E = 3 kPa)
N_MICRO = 2000                # same number of microstructures as the paper
N_TRAIN_MICRO = 1600          # 80/20 split, as in the paper
LAM_TRAIN = np.linspace(1.0, 1.2, 11)
LAM_TEST = np.linspace(0.7, 2.0, 66)
NOISE = 0.03


def mu_true(phi, r):
    """Effective shear modulus of the composite hydrogel (kPa)."""
    guth_gold = 1.0 + 2.5 * phi + 14.1 * phi ** 2
    size = 1.0 + 0.10 * (1.0 / r - 1.0)          # smaller particles -> stiffer
    return MU_M * guth_gold * size


def neo_hookean_P(mu, lam):
    """Nominal (1st Piola) uniaxial stress, incompressible Neo-Hookean."""
    return mu * (lam - lam ** -2)


phi = np.random.uniform(0.17, 0.59, N_MICRO)
r = np.random.uniform(0.5, 1.5, N_MICRO)
mu = mu_true(phi, r)
idx = np.random.permutation(N_MICRO)
tr, te = idx[:N_TRAIN_MICRO], idx[N_TRAIN_MICRO:]


def build(ids, lams, noisy):
    P, L, X = [], [], []
    for i in ids:
        p = neo_hookean_P(mu[i], lams)
        if noisy:
            p = p * (1 + NOISE * np.random.randn(len(lams)))
        P.append(p); L.append(lams); X.append(np.tile([phi[i], r[i]], (len(lams), 1)))
    return (torch.tensor(np.vstack(X)), torch.tensor(np.concatenate(L))[:, None],
            torch.tensor(np.concatenate(P))[:, None])


X_tr, L_tr, P_tr = build(tr, LAM_TRAIN, noisy=True)
X_te, L_te, P_te = build(te, LAM_TEST, noisy=False)

# normalise microstructure inputs to [0, 1]
lo, hi = torch.tensor([0.17, 0.5]), torch.tensor([0.59, 1.5])
norm = lambda x: (x - lo) / (hi - lo)


# ------------------------------------------------------------------ models
class PhysicsNH(nn.Module):
    """NN predicts mu_eff; stress = dW/dlambda of a Neo-Hookean energy."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(),
                                 nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))

    def mu(self, x):
        return nn.functional.softplus(self.net(norm(x))) * MU_M   # mu > 0

    def energy(self, x, lam):
        I1 = lam ** 2 + 2.0 / lam
        return 0.5 * self.mu(x) * (I1 - 3.0)

    def forward(self, x, lam):
        lam = lam.clone().requires_grad_(True)
        W = self.energy(x, lam)
        P, = torch.autograd.grad(W.sum(), lam, create_graph=self.training)
        return P


class BlackBox(nn.Module):
    """Purely data-driven MLP: (phi, r, lambda) -> P."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64),
                                 nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, x, lam):
        return self.net(torch.cat([norm(x), (lam - 1.0) / 0.2], dim=1))


def train(model, epochs=3000, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1000, 0.3)
    hist = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = ((model(X_tr, L_tr) - P_tr) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        hist.append(loss.item())
    return hist


pinn, bb = PhysicsNH(), BlackBox()
h_p = train(pinn)
h_b = train(bb)
pinn.eval(); bb.eval()

# ------------------------------------------------------------------ evaluation
def r2(y, yh):
    return 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()


Pp = pinn(X_te, L_te).detach()
with torch.no_grad():
    Pb = bb(X_te, L_te)
lam = L_te.squeeze()
inside = (lam >= 1.0) & (lam <= 1.2)
outside = ~inside

mu_pred = pinn.mu(torch.tensor(np.c_[phi[te], r[te]])).detach().numpy().ravel()
metrics = {
    "R2_mu_test": float(r2(mu[te], mu_pred)),
    "mean_abs_rel_err_mu_test_%": float(np.mean(np.abs(mu_pred - mu[te]) / mu[te]) * 100),
    "physics_R2_stress_training_range": float(r2(P_te[inside], Pp[inside])),
    "blackbox_R2_stress_training_range": float(r2(P_te[inside], Pb[inside])),
    "physics_R2_stress_extrapolation": float(r2(P_te[outside], Pp[outside])),
    "blackbox_R2_stress_extrapolation": float(r2(P_te[outside], Pb[outside])),
    "physics_stress_at_lambda1_kPa": float(pinn(X_te[:1], torch.ones(1, 1)).abs().item()),
    "blackbox_stress_at_lambda1_kPa_mean_abs": float(
        bb(X_te[::66], torch.ones(len(te), 1)).abs().mean().item()),
}
print(json.dumps(metrics, indent=2))
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# ------------------------------------------------------------------ figures
TRUTH, PHYS, BB_C = "#191919", "#257de0", "#f47230"
GRID, TXT2 = "#e5e5e5", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": "#191919",
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False})

# Fig 1: stress-stretch curves for three held-out microstructures
order = np.argsort(phi[te])
picks = [order[20], order[200], order[380]]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, k in zip(axes, picks):
    s = slice(k * 66, (k + 1) * 66)
    ax.axvspan(1.0, 1.2, color="#f2f2f2", zorder=0)
    ax.text(1.1, 0.97, "training\nrange", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=TXT2)
    ax.axhline(0, color=GRID, lw=1)
    ax.plot(LAM_TEST, P_te[s].squeeze(), color=TRUTH, lw=2, label="Neo-Hookean truth")
    ax.plot(LAM_TEST, Pp[s].squeeze(), color=PHYS, lw=2, ls="--", label="Physics-constrained NN")
    ax.plot(LAM_TEST, Pb[s].squeeze(), color=BB_C, lw=2, label="Black-box NN")
    i = te[k]
    ax.set_title(f"Vf = {phi[i]*100:.0f} %,  r = {r[i]:.2f} µm", fontsize=10)
    ax.set_xlabel("Stretch λ")
    ax.grid(color=GRID, lw=0.6)
axes[0].set_ylabel("Nominal stress P (kPa)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.85))
fig.suptitle("Held-out microstructures: trained on λ = 1.0–1.2, tested on λ = 0.7–2.0",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("fig1_stress_stretch.png", dpi=200)

# Fig 2: parity of learned shear modulus
fig, ax = plt.subplots(figsize=(4.4, 4.2))
lims = [mu[te].min() * 0.95, mu[te].max() * 1.05]
ax.plot(lims, lims, color=GRID, lw=1.5)
ax.scatter(mu[te], mu_pred, s=10, color=PHYS, alpha=0.7, edgecolor="none")
ax.set_xlabel("True μ_eff (kPa)"); ax.set_ylabel("Predicted μ_eff (kPa)")
ax.set_title(f"Learned shear modulus, 400 test cases (R² = {metrics['R2_mu_test']:.3f})",
             fontsize=9.5, loc="left")
ax.set_xlim(lims); ax.set_ylim(lims); ax.grid(color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig("fig2_mu_parity.png", dpi=200)

# Fig 3: error vs stretch
err_p = (Pp - P_te).abs().squeeze().reshape(len(te), 66).mean(0)
err_b = (Pb - P_te).abs().squeeze().reshape(len(te), 66).mean(0)
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.axvspan(1.0, 1.2, color="#f2f2f2", zorder=0)
ax.plot(LAM_TEST, err_p, color=PHYS, lw=2, label="Physics-constrained NN")
ax.plot(LAM_TEST, err_b, color=BB_C, lw=2, label="Black-box NN")
ax.set_yscale("log"); ax.set_xlabel("Stretch λ"); ax.set_ylabel("Mean |error| (kPa)")
ax.set_title("Prediction error across stretch (shaded = training range)", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8); ax.grid(color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig("fig3_error_vs_stretch.png", dpi=200)
print("figures written")
