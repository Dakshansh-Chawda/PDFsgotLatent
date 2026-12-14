"""
Shared pieces for the toy-model experiments of PDFsgotLatent.pdf (latent_mcmc.py, cvae.py).

    the toy problem      FK table A, covariance C, grids, level-1 datasets  (bayesian-pdf-toy, unchanged)
    the prior            Gaussian random functions xf ~ N(m, K): the "fake universes" of Step 2
    the exact answer     p(xf | D) = N(m_post, Sigma_post), Eq. (5), because prior and A are linear-Gaussian
    the decoder          f(c; x): an MLP queried at any x, c = z or (z, embedding of D)
    the scoring          W2 to the exact posterior (Eq. (6)), coverage, the paper's estimators, figures

Import this module BEFORE numpy/torch in a script: it fixes the number of threads (VAE_THREADS, default 2),
which only works before those libraries load. More threads only make small networks slower on a CPU
and starve other programs (VS Code in WSL).
"""
import os

NTHREADS = os.environ.get("VAE_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, NTHREADS)

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(int(NTHREADS))
torch.set_num_interop_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bayesian-pdf-toy"))
from toypdf import problem as tp  # noqa: E402
from toypdf.metrics import score  # noqa: E402

# ------------------------------------------------------------------------------- toy problem pieces
X = tp.X_ALL[:-1]                       # (150,) fit grid (50) then eval grid (100), the order score() expects
NF = tp.NF
FIT, EV = slice(0, NF), slice(NF, None)
FK = tp.fk_table()                      # (40, 50): A of Eq. (2), acts on xf at X_FIT = X[:NF]
H = np.concatenate([FK, np.zeros((tp.N_DAT, len(X) - NF))], 1)   # (40, 150): A on the full grid
COV = tp.make_problem(0)["cov"]         # the same C for every toy dataset
L_C = np.linalg.cholesky(COV)
DAT = tp.REGIONS["dat"]                 # data region on the eval grid
XT = torch.tensor(X)                    # float64 everywhere: small nets, and HMC wants the precision
torch.set_default_dtype(torch.float64)


def prior_mean(x):
    """Centre of the family of truths. Same small-x power as the toy truth, different shape."""
    return 1.6 * x**0.4 * (1 - x) ** 3 * (1 + 2 * np.sqrt(x) - 1.5 * x)


class Prior:
    """xf ~ N(m, K), K(x, x') = s(x) s(x') exp(-(ln x - ln x')^2 / 2 ell^2), s = sd * m."""

    def __init__(self, ell=1.5, sd=0.3):
        self.m = prior_mean(X)
        self.s = sd * self.m
        lx = np.log(X)
        K = self.s[:, None] * self.s[None] * np.exp(-0.5 * (lx[:, None] - lx[None]) ** 2 / ell**2)
        self.K = K + 1e-8 * np.mean(np.diag(K)) * np.eye(len(X))     # jitter: neighbouring points almost equal
        self.L = np.linalg.cholesky(self.K)
        self.d_m = FK @ self.m[FIT]                                    # data of the prior mean

    def truths(self, g, n):
        """(n, 150) draws xf^(k) from the prior."""
        return self.m + g.normal(size=(n, len(X))) @ self.L.T

    def universes(self, g, n):
        """(n, 150) truths and (n, 40) data D^(k) = A xf^(k) + eps, eps ~ N(0, C): Eq. (7)."""
        f = self.truths(g, n)
        return f, f[:, FIT] @ FK.T + g.normal(size=(n, tp.N_DAT)) @ L_C.T

    def posterior(self, d):
        """Eq. (5) with a non-zero prior mean: (150,) mean and (150, 150) covariance of xf | D."""
        S = H @ self.K @ H.T + COV
        G = np.linalg.solve(S, H @ self.K).T                           # K H^T S^-1
        return self.m + G @ (d - self.d_m), self.K - G @ H @ self.K

    def whiten_d(self, d):
        """C^{-1/2} (D - A m): the network input for data, unit-variance noise, centred on the prior."""
        return np.linalg.solve(L_C, (np.atleast_2d(d) - self.d_m).T).T

    def scale_f(self, f):
        """(f - m) / s: the network input for a PDF, order one at every x."""
        return (np.atleast_2d(f) - self.m) / self.s


# ------------------------------------------------------------------------------- networks
def mlp(n_in, n_out, width, depth=2):
    layers, n = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(n, width), nn.SiLU()]
        n = width
    return nn.Sequential(*layers, nn.Linear(n, n_out))


class Decoder(nn.Module):
    """f(c; x) = x^0.4 (1 - x)^3 * NN(c, x, ln x / ln 1e-5), queried at any x; c (B, n_c) -> (B, P)."""

    def __init__(self, n_c, width):
        super().__init__()
        self.net = mlp(n_c + 2, 1, width)

    def forward(self, c, x):
        B, P = c.shape[0], x.shape[0]
        feats = torch.stack([x, torch.log(x) / np.log(1e-5)], -1)                 # (P, 2), both in [0, 1]
        inp = torch.cat([c[:, None].expand(B, P, -1), feats[None].expand(B, P, 2)], -1)
        return x**0.4 * (1 - x) ** 3 * self.net(inp)[..., 0]


class GaussHead(nn.Module):
    """MLP -> (mu, log sigma^2) of a diagonal Gaussian over z."""

    def __init__(self, n_in, dz, width):
        super().__init__()
        self.net = mlp(n_in, 2 * dz, width)

    def forward(self, inp):
        mu, logvar = self.net(inp).chunk(2, -1)
        return mu, logvar


def gauss_nll(f, mean, log_s2):
    """-log N(f; mean, diag exp(log_s2)), summed over x: the reconstruction term with a learned width."""
    return 0.5 * (((f - mean) ** 2) * torch.exp(-log_s2) + log_s2 + np.log(2 * np.pi)).sum(-1)


def kl_diag(mu_q, lv_q, mu_p=None, lv_p=None):
    """KL(N(mu_q, e^lv_q) || N(mu_p, e^lv_p)) summed over z; the prior defaults to N(0, I)."""
    if mu_p is None:
        return (-0.5 * (1 + lv_q - mu_q**2 - lv_q.exp())).sum(-1)
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) * torch.exp(-lv_p) - 1).sum(-1)


def t(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float64))


# ------------------------------------------------------------------------------- scoring
def sqrtm_psd(S):
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def w2(m1, S1, m2, S2):
    """Eq. (6), split into the part from the means and the part from the covariances."""
    r2 = sqrtm_psd(S2)
    return float(np.sum((m1 - m2) ** 2)), float(np.trace(S1 + S2 - 2 * sqrtm_psd(r2 @ S1 @ r2)))


def evaluate(prior, sample, g, out, label, n_test=200, n_members=500, extra_lines=()):
    """
    Score a method against the exact posterior and on the paper's toy datasets.

    sample(d (n_d, 40), n) -> (n_d, n, 150) PDFs for every dataset in the batch.
    Writes summary.txt and bands.png to `out`; returns the summary text.
    """
    lines = list(extra_lines)

    # (1) held-out fake universes, exact posterior known (Step 1.3), closure coverage (Step 5.3)
    f_test, d_test = prior.universes(g, n_test)
    ens_all = sample(d_test, n_members)
    wm, wc, wp, ratio, cov_m, cov_e = [], [], [], [], [], []
    for k in range(n_test):
        ens = ens_all[k][:, EV]
        mp, Sp = prior.posterior(d_test[k])
        m1, S1 = ens.mean(0), np.cov(ens.T)
        a, b = w2(m1, S1, mp[EV], Sp[EV, EV])
        wm.append(a), wc.append(b)
        wp.append(sum(w2(prior.m[EV], prior.K[EV, EV], mp[EV], Sp[EV, EV])))
        sd_v, sd_e = np.sqrt(np.diag(S1)), np.sqrt(np.clip(np.diag(Sp)[EV], 0, None))
        ratio.append(np.median((sd_v / sd_e)[DAT]))
        cov_m.append(np.mean(np.abs(m1 - f_test[k, EV]) < sd_v))
        cov_e.append(np.mean(np.abs(mp[EV] - f_test[k, EV]) < sd_e))
    lines += [
        f"== exact-posterior test, {n_test} held-out fake universes, eval grid ==",
        f"W2^2 total            {np.mean(wm) + np.mean(wc):.4e}",
        f"   from the mean      {np.mean(wm):.4e}",
        f"   from the cov       {np.mean(wc):.4e}",
        f"W2^2 prior->posterior {np.mean(wp):.4e}   (scale: how far the data move the answer)",
        f"sd_method / sd_exact  {np.median(ratio):.3f}   (median, data region; 1 = right uncertainty)",
        f"   10%-90% over universes: {np.quantile(ratio, 0.1):.3f} - {np.quantile(ratio, 0.9):.3f}",
        f"1-sigma coverage of the truth: method {np.mean(cov_m):.3f}, exact posterior {np.mean(cov_e):.3f}",
        "",
    ]

    # (2) the toy datasets of the paper (truth = toypdf.problem.truth_xf), the paper's estimators
    probs = [tp.make_problem(s) for s in range(8)]
    ens_toy = sample(np.stack([p["d1"] for p in probs]), n_members)
    rows_m, rows_e = [], []
    for s, prob in enumerate(probs):
        mp, Sp = prior.posterior(prob["d1"])
        ex = mp + g.normal(size=(n_members, len(X))) @ np.linalg.cholesky(Sp + 1e-10 * np.eye(len(X))).T
        rows_m.append(score(prob, ens_toy[s])), rows_e.append(score(prob, ex))

    def agg(rows):
        m = lambda k: np.mean([r[k] for r in rows])
        return dict(R_bv=np.sqrt(m("B") / m("V")), phi=np.sqrt(m("V")), xi=m("xi"), chi2=m("chi2"),
                    crps_dat=m("crps_dat"), cov_dat=m("cov_dat"), cov_ext=m("cov_ext"), cov_lgx=m("cov_lgx"))

    pull = np.abs(tp.truth_xf(X) - prior.m)[EV] / np.sqrt(np.diag(prior.K))[EV]
    lines += [f"== toy datasets 0-7 of bayesian-pdf-toy (paper estimators; toy truth vs prior: max pull "
              f"{pull.max():.2f} sigma) ==", f"{'':16s}" + "".join(f"{k:>10s}" for k in agg(rows_m))]
    for name, rows in ((label, rows_m), ("exact posterior", rows_e)):
        lines.append(f"{name[:16]:16s}" + "".join(f"{v:10.3f}" for v in agg(rows).values()))
    text = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    bands_figure(prior, ens_toy[0], probs[0], os.path.join(out, "bands.png"), label)
    return text


def bands_figure(prior, ens, prob, path, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mp, Sp = prior.posterior(prob["d1"])
    xe, sde = X[EV], np.sqrt(np.clip(np.diag(Sp)[EV], 0, None))
    m, s = ens[:, EV].mean(0), ens[:, EV].std(0)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, xs in zip(axs[:2], ("log", "linear")):
        ax.fill_between(xe, mp[EV] - sde, mp[EV] + sde, color="C0", alpha=0.3, label="exact posterior, 1$\\sigma$")
        ax.plot(xe, m, "C1"), ax.plot(xe, m - s, "C1--", lw=1), ax.plot(xe, m + s, "C1--", lw=1, label=f"{label}, 1$\\sigma$")
        ax.plot(xe, tp.truth_xf(xe), "k", lw=1, label="toy truth")
        ax.plot(xe, prior.m[EV], "k:", lw=1, label="prior mean")
        ax.axvspan(*tp.DATA_REGION, color="0.9", zorder=0)
        ax.set_xscale(xs), ax.set_xlabel("x"), ax.set_ylabel("x f(x)")
    axs[0].legend(fontsize=8)
    axs[2].plot(xe, s / sde, "C1")
    axs[2].axhline(1, color="k", lw=0.8), axs[2].axvspan(*tp.DATA_REGION, color="0.9", zorder=0)
    axs[2].set_xscale("log"), axs[2].set_xlabel("x"), axs[2].set_ylabel("sd / sd exact"), axs[2].set_ylim(0, 2)
    fig.suptitle(f"toy dataset 0: {label} vs exact posterior; grey = data region")
    fig.tight_layout(), fig.savefig(path, dpi=130), plt.close(fig)


def loss_figure(hist, names, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = np.array(hist)
    fig, axs = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3))
    for i, (ax, n) in enumerate(zip(np.atleast_1d(axs), names)):
        ax.plot(h[:, i]), ax.set_title(n)
        if np.all(h[:, i] > 0):
            ax.set_yscale("log")
    fig.tight_layout(), fig.savefig(path, dpi=110), plt.close(fig)


def outdir(name, args, tag):
    out = os.path.join(HERE, "results", name, tag)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "options.json"), "w") as fh:
        json.dump(vars(args), fh, indent=1)
    return out
