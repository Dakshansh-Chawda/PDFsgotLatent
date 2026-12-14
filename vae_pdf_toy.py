"""
VAE for the toy PDF problem of bayesian-pdf-toy: Steps 1.3, 2, 3 and 6.1 of PDFsgotLatent.pdf.

    data D (40 observables) --encoder q(z|D)--> z (d_z numbers) --decoder f(z; x)--> xf(x) at any x

WHAT IS REUSED FROM THE TOY (bayesian-pdf-toy/toypdf/problem.py)
    fk_table()      the operator A of Eq. (2): 40 smooth kernels acting on xf on X_FIT (50 points)
    make_problem()  the experimental covariance C (3% uncorrelated + 2% correlated) and the
                    level-1 datasets d1 of seeds 0-7, the same ones the paper's methods are run on
    X_FIT, X_EVAL   the fit grid (where A acts) and the evaluation grid (100 points, 1e-5..0.9)
    metrics.score   the paper's estimators (R_bv, xi, CRPS, coverage), so the VAE lands in the same table

WHAT IS NEW
    Fake universes (Step 2). Truths are drawn from a Gaussian prior on xf on the grid,
        xf ~ N(m, K),  K(x, x') = s(x) s(x') exp(-(ln x - ln x')^2 / 2 l^2),  s = 0.3 m,
    and pushed through the toy FK table with the toy noise: D = A xf_fit + eps, eps ~ N(0, C).
    Because the prior is Gaussian and A is linear, the posterior p(xf | D) is known exactly
    (Eq. (5)), so the VAE's band can be scored against it with W2 (Eq. (6)) -- Step 1.3.
    The prior mean m is deliberately NOT the toy truth, so on the toy datasets the truth is a
    draw-like function of the prior, not its centre.

    Encoder: MLP on the whitened data C^{-1/2} (D - A m)        -> mu(D), log sigma^2(D)
    Decoder: MLP on (z, x, log x), times the preprocessing x^0.4 (1 - x)^3
    Loss (Eq. (4), with an explicit reconstruction width sigma_rec):
        sum_x [f(z; x) - xf_true(x)]^2 / (2 sigma_rec^2) + beta * KL(q(z|D) || N(0, I))
    The PDF's Eq. (4) is sigma_rec^2 = 1/2. KL annealing (Step 1.4): beta ramps from 0 over --warmup steps.

Run (from anywhere; needs torch, numpy, matplotlib, e.g. the `vaepdf` conda env):
    python vae_pdf_toy.py                          # d_z = 4, 6000 steps, a few minutes on CPU
    python vae_pdf_toy.py --dz 8 --beta 0.5 --sigma-rec 0.02 --tag dz8
Outputs in results/pdf_toy/<tag>/: summary.txt, bands.png, traversals.png, loss.png, model.pt
"""
import argparse
import json
import os

NTHREADS = os.environ.get("VAE_THREADS", "2")     # small nets: more threads only add contention
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, NTHREADS)            # must be set before numpy/torch are imported
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bayesian-pdf-toy"))
from toypdf import problem as tp          # noqa: E402  (the toy problem, unchanged)
from toypdf.metrics import score          # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dz", type=int, default=4, help="latent dimension")
p.add_argument("--beta", type=float, default=1.0, help="weight of the KL term")
p.add_argument("--sigma-rec", type=float, default=0.01,
               help="reconstruction width; Eq. (4) of the notes is 1/sqrt(2) = 0.707")
p.add_argument("--warmup", type=int, default=1500, help="KL annealing steps (0 = off)")
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--batch", type=int, default=128, help="fake universes per step (fresh every step)")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--width", type=int, default=64, help="hidden units of encoder and decoder")
p.add_argument("--prior-ell", type=float, default=1.5, help="GP correlation length in ln x")
p.add_argument("--prior-sd", type=float, default=0.3, help="GP relative width s(x) / m(x)")
p.add_argument("--n-members", type=int, default=500, help="decoded PDFs per dataset")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None, help="output subfolder (default: built from the options)")
args = p.parse_args()

torch.manual_seed(args.seed)
torch.set_num_threads(int(NTHREADS))
torch.set_num_interop_threads(1)
g = np.random.default_rng(args.seed)
tag = args.tag or f"dz{args.dz}_b{args.beta:g}_s{args.sigma_rec:g}"
OUT = os.path.join(HERE, "results", "pdf_toy", tag)
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------------------- toy problem pieces
X = tp.X_ALL[:-1]                       # (150,) fit grid (50) then eval grid (100); score() wants this order
NF = tp.NF
FK = tp.fk_table()                      # (40, 50): A of Eq. (2), acts on xf at X_FIT = X[:NF]
H = np.concatenate([FK, np.zeros((tp.N_DAT, len(X) - NF))], 1)   # (40, 150): A on the full grid
COV = tp.make_problem(0)["cov"]         # C is the same for every toy dataset (built from the truth's d0)
L_C = np.linalg.cholesky(COV)


# ------------------------------------------------------------------------------- prior = fake universes
def prior_mean(x):
    """Centre of the family of truths. Same small-x power as the toy truth, different shape."""
    return 1.6 * x**0.4 * (1 - x) ** 3 * (1 + 2 * np.sqrt(x) - 1.5 * x)


M0 = prior_mean(X)
_s = args.prior_sd * M0
_lx = np.log(X)
K0 = _s[:, None] * _s[None] * np.exp(-0.5 * (_lx[:, None] - _lx[None]) ** 2 / args.prior_ell**2)
K0 += 1e-8 * np.mean(np.diag(K0)) * np.eye(len(X))       # jitter: neighbouring points are almost identical
L_K = np.linalg.cholesky(K0)
D_M0 = FK @ M0[:NF]                                       # data of the prior mean, used to centre D


def fake_universes(n):
    """(n, 150) truths xf^(k) and (n, 40) data D^(k) = A xf^(k) + eps, Eq. (7)."""
    f = M0 + g.normal(size=(n, len(X))) @ L_K.T
    d = f[:, :NF] @ FK.T + g.normal(size=(n, tp.N_DAT)) @ L_C.T
    return f, d


def exact_posterior(d):
    """Eq. (5) for a prior with non-zero mean: mean (150,) and covariance (150, 150) of xf | D."""
    S = H @ K0 @ H.T + COV
    G = np.linalg.solve(S, H @ K0).T                      # K H^T S^-1
    return M0 + G @ (d - D_M0), K0 - G @ H @ K0


def whiten(d):
    """C^{-1/2} (D - A m): unit-variance noise, centred on the prior mean (Step 3.1)."""
    return np.linalg.solve(L_C, (d - D_M0).T).T


# ------------------------------------------------------------------------------- the model
class Encoder(nn.Module):
    def __init__(self, w, dz):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(tp.N_DAT, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2 * dz))

    def forward(self, dw):
        mu, logvar = self.net(dw).chunk(2, -1)
        return mu, logvar


class Decoder(nn.Module):
    """f(z; x) = x^0.4 (1 - x)^3 * NN(z, x, ln x / ln 1e-5): can be queried at any x."""

    def __init__(self, w, dz):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dz + 2, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 1))

    def forward(self, z, x):
        # z (B, dz), x (P,) -> (B, P)
        B, P = z.shape[0], x.shape[0]
        feats = torch.stack([x, torch.log(x) / np.log(1e-5)], -1)               # (P, 2), both in [0, 1]
        inp = torch.cat([z[:, None].expand(B, P, -1), feats[None].expand(B, P, 2)], -1)
        return x**0.4 * (1 - x) ** 3 * self.net(inp)[..., 0]


enc, dec = Encoder(args.width, args.dz), Decoder(args.width, args.dz)
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
XT = torch.tensor(X, dtype=torch.float32)


def to_t(a):
    return torch.tensor(a, dtype=torch.float32)


def loss_terms(f, d):
    mu, logvar = enc(to_t(whiten(d)))
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)          # reparameterisation
    rec = ((dec(z, XT) - to_t(f)) ** 2).sum(-1).mean() / (2 * args.sigma_rec**2)
    kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp())).sum(-1).mean()
    return rec, kl


# ------------------------------------------------------------------------------- training
hist = []
t0 = time.time()
for step in range(1, args.steps + 1):
    f, d = fake_universes(args.batch)                    # infinite supply: no overfitting to a training set
    rec, kl = loss_terms(f, d)
    w_kl = min(1.0, step / args.warmup) if args.warmup else 1.0
    loss = rec + args.beta * w_kl * kl
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    hist.append((rec.item(), kl.item()))
    if step % 500 == 0 or step == 1:
        print(f"step {step:5d}  rec {rec.item():10.3f}  KL {kl.item():7.3f}  (KL weight {args.beta * w_kl:.2f})"
              f"  {time.time() - t0:5.1f}s", flush=True)
torch.save(dict(enc=enc.state_dict(), dec=dec.state_dict(), args=vars(args)), os.path.join(OUT, "model.pt"))


# ------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def decode_ensemble(d, n=args.n_members):
    """One D -> q(z|D) -> n samples of z -> (n, 150) PDFs, and the encoder's mu, sigma (Step 3.3)."""
    mu, logvar = enc(to_t(whiten(d[None])))
    z = mu + torch.exp(0.5 * logvar) * torch.randn(n, args.dz)
    return dec(z, XT).numpy().astype(np.float64), mu[0].numpy(), torch.exp(0.5 * logvar[0]).numpy()


def sqrtm_psd(S):
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def w2(m1, S1, m2, S2):
    """Eq. (6), split into the mean part and the covariance part."""
    r2 = sqrtm_psd(S2)
    return float(np.sum((m1 - m2) ** 2)), float(np.trace(S1 + S2 - 2 * sqrtm_psd(r2 @ S1 @ r2)))


EV = slice(NF, None)                                     # evaluation grid
dat = tp.REGIONS["dat"]
lines = [f"options: {json.dumps(vars(args))}", ""]

# (1) exact-posterior test on held-out fake universes (Step 1.3) and closure coverage (Step 5.3)
nt = 200
f_test, d_test = fake_universes(nt)
w_mean, w_cov, w_prior, sd_ratio, cov_vae, cov_ex, active = [], [], [], [], [], [], []
for k in range(nt):
    ens, mu_z, sd_z = decode_ensemble(d_test[k])
    mp, Sp = exact_posterior(d_test[k])
    m1, S1 = ens[:, EV].mean(0), np.cov(ens[:, EV].T)
    a, b = w2(m1, S1, mp[EV], Sp[EV, EV])
    w_mean.append(a), w_cov.append(b)
    w_prior.append(sum(w2(M0[EV], K0[EV, EV], mp[EV], Sp[EV, EV])))
    sd_v, sd_e = np.sqrt(np.diag(S1)), np.sqrt(np.clip(np.diag(Sp[EV, EV]), 0, None))
    sd_ratio.append(np.median((sd_v / sd_e)[dat]))
    cov_vae.append(np.mean(np.abs(m1 - f_test[k, EV]) < sd_v))
    cov_ex.append(np.mean(np.abs(mp[EV] - f_test[k, EV]) < sd_e))
    active.append(sd_z)
active = np.mean(active, 0)
lines += [
    f"== exact-posterior test, {nt} held-out fake universes, eval grid (Step 1.3) ==",
    f"W2^2 total            {np.mean(w_mean) + np.mean(w_cov):.4e}",
    f"   from the mean      {np.mean(w_mean):.4e}",
    f"   from the cov       {np.mean(w_cov):.4e}",
    f"W2^2 prior->posterior {np.mean(w_prior):.4e}   (scale: how far the data move the answer)",
    f"sd_VAE / sd_exact     {np.median(sd_ratio):.3f}   (median over universes, data region; 1 = right uncertainty)",
    f"1-sigma coverage of the truth (Step 5.3): VAE {np.mean(cov_vae):.3f}, exact posterior {np.mean(cov_ex):.3f}",
    f"encoder sigma per latent (averaged): {np.array2string(active, precision=3)}"
    "   (close to 1 = unused latent / posterior collapse)",
    "",
]

# (2) the paper's toy datasets (truth = toypdf.problem.truth_xf), same estimators as the paper
rows_v, rows_e = [], []
for seed in range(8):
    prob = tp.make_problem(seed)
    ens, _, _ = decode_ensemble(prob["d1"])
    mp, Sp = exact_posterior(prob["d1"])
    ex = mp + g.normal(size=(args.n_members, len(X))) @ np.linalg.cholesky(Sp + 1e-10 * np.eye(len(X))).T
    rows_v.append(score(prob, ens)), rows_e.append(score(prob, ex))
    if seed == 0:
        ens0, mp0, Sp0 = ens, mp, Sp


def agg(rows):
    m = lambda k: np.mean([r[k] for r in rows])
    return dict(R_bv=np.sqrt(m("B") / m("V")), phi=np.sqrt(m("V")), xi=m("xi"), chi2=m("chi2"),
                crps_dat=m("crps_dat"), cov_dat=m("cov_dat"), cov_ext=m("cov_ext"), cov_lgx=m("cov_lgx"))


trow = tp.truth_xf(X)
pull = np.abs(trow - M0)[EV] / np.sqrt(np.diag(K0))[EV]       # is the toy truth a plausible draw?
lines += [f"== toy datasets 0-7 of bayesian-pdf-toy (paper estimators; toy truth vs prior: max pull {pull.max():.2f} sigma) ==",
          f"{'':16s}" + "".join(f"{k:>10s}" for k in agg(rows_v))]
for name, rows in (("VAE", rows_v), ("exact posterior", rows_e)):
    lines.append(f"{name:16s}" + "".join(f"{v:10.3f}" for v in agg(rows).values()))
summary = "\n".join(lines)
print("\n" + summary)
with open(os.path.join(OUT, "summary.txt"), "w") as fh:
    fh.write(summary + "\n")

# ------------------------------------------------------------------------------- figures
import matplotlib                                       # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402

xe = X[EV]
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
sde = np.sqrt(np.clip(np.diag(Sp0)[EV], 0, None))
for ax, xs in zip(axs, ("log", "linear")):
    ax.fill_between(xe, mp0[EV] - sde, mp0[EV] + sde, color="C0", alpha=0.3, label="exact posterior, 1$\\sigma$")
    m, s = ens0[:, EV].mean(0), ens0[:, EV].std(0)
    ax.plot(xe, m, "C1"), ax.plot(xe, m - s, "C1--", lw=1), ax.plot(xe, m + s, "C1--", lw=1, label="VAE, 1$\\sigma$")
    ax.plot(xe, tp.truth_xf(xe), "k", lw=1, label="toy truth")
    ax.plot(xe, M0[EV], "k:", lw=1, label="prior mean")
    ax.axvspan(*tp.DATA_REGION, color="0.9", zorder=0)
    ax.set_xscale(xs), ax.set_xlabel("x"), ax.set_ylabel("x f(x)")
axs[0].legend(fontsize=8)
fig.suptitle(f"toy dataset 0: VAE ({tag}) vs exact posterior; grey = data region")
fig.tight_layout(), fig.savefig(os.path.join(OUT, "bands.png"), dpi=130), plt.close(fig)

# latent traversals (Step 6.1): move one z_i from -2 to 2, others at 0
with torch.no_grad():
    nshow = min(args.dz, 8)
    fig, axs = plt.subplots(1, nshow, figsize=(3 * nshow, 3), squeeze=False)
    for i in range(nshow):
        for v in np.linspace(-2, 2, 5):
            z = torch.zeros(1, args.dz)
            z[0, i] = v
            axs[0, i].plot(xe, dec(z, XT)[0, EV].numpy(), color=plt.cm.coolwarm((v + 2) / 4))
        axs[0, i].set_xscale("log"), axs[0, i].set_title(f"z{i + 1}  (enc. sigma {active[i]:.2f})", fontsize=9)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "traversals.png"), dpi=110), plt.close(fig)

h = np.array(hist)
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].semilogy(h[:, 0]), ax[0].set_title("reconstruction")
ax[1].plot(h[:, 1]), ax[1].set_title("KL")
fig.tight_layout(), fig.savefig(os.path.join(OUT, "loss.png"), dpi=110), plt.close(fig)
print(f"\nwrote {OUT}")
