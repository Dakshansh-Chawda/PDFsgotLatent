"""
Step 7 of PDFsgotLatent.pdf on the toy model: the decoder as an explicit prior, posterior by HMC in z.

STAGE 1 -- learn the prior. An ordinary (unconditional) VAE on the truths alone, no data:
        xf --encoder q(z | xf)--> z --decoder f_theta(z; x)--> xf,
        loss = -log N(xf; f_theta(z), diag sigma_x^2) + KL(q(z | xf) || N(0, I))     (the ELBO)
    sigma_x (one per x) is learned with the rest: it is the part of xf the d_z latents do not capture.
    After training, the learned prior on PDFs is   xf = f_theta(z) + eta,  z ~ N(0, I),  eta ~ N(0, sigma_x^2).
    prior_check.png compares it with the true prior of the fake universes.

STAGE 2 -- sample the posterior in latent space, Eq. (10), for every dataset D:
        p(z | D) ∝ N(D; A f_theta(z), C_eff) N(z; 0, I),     C_eff = C + A diag(sigma_x^2) A^T
    The decoder residual eta is integrated out exactly (A is linear), so it enters as extra data noise.
    Sampler: HMC, many chains per dataset, all datasets of a batch at once (everything is batched):
        1. Adam on -log p(z | D) from random starts (gets every chain to the bulk)
        2. warm-up windows: tune the step size to ~75% acceptance, then estimate the posterior mean and
           covariance of z from the window and run the next window in the whitened coordinates
           u = L^{-1} (z - mu) (a dense mass matrix, as in Stan)
        3. sampling: fixed step size; split-Rhat across chains as a convergence check
    The PDFs of the ensemble are f_theta(z) at the sampled z.

    The decoder was trained on fake universes, never on the data it is applied to: no circularity.
    Here the exact posterior is known, so the gap to it measures the error of the learned prior;
    the gap between the encoder of cvae.py and this sampler is the amortisation error.

Run (vaepdf env):
    python latent_mcmc.py                     # d_z = 8; about 15-20 minutes on 2 threads
    python latent_mcmc.py --dz 4 --tag dz4
Outputs in results/latent_mcmc/<tag>/: summary.txt, bands.png, prior_check.png, loss.png, model.pt
"""
import argparse
import time

import toy_common as tc  # noqa: I001  (first: fixes the thread count before numpy/torch load)
import numpy as np
import torch

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dz", type=int, default=8, help="latent dimension (the prior needs ~7 for 99.9%% of its variance)")
p.add_argument("--steps", type=int, default=8000, help="stage 1 training steps")
p.add_argument("--batch", type=int, default=128, help="fake truths per step (fresh every step)")
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--width", type=int, default=64)
p.add_argument("--warmup", type=int, default=2000, help="KL annealing steps of stage 1")
p.add_argument("--chains", type=int, default=8, help="HMC chains per dataset")
p.add_argument("--leapfrog", type=int, default=10, help="leapfrog steps per HMC iteration")
p.add_argument("--windows", default="100,50,100", help="warm-up windows; the metric is re-estimated after each")
p.add_argument("--tune", type=int, default=50, help="final step-size tuning iterations")
p.add_argument("--samples", type=int, default=150, help="HMC iterations kept per chain")
p.add_argument("--no-marg", action="store_true", help="ignore the decoder residual sigma_x in the likelihood")
p.add_argument("--prior-ell", type=float, default=1.5)
p.add_argument("--prior-sd", type=float, default=0.3)
p.add_argument("--n-test", type=int, default=100, help="held-out fake universes for the exact test")
p.add_argument("--n-members", type=int, default=500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None)
args = p.parse_args()

torch.manual_seed(args.seed)
g = np.random.default_rng(args.seed)
prior = tc.Prior(args.prior_ell, args.prior_sd)
OUT = tc.outdir("latent_mcmc", args, args.tag or f"dz{args.dz}")

# =============================================================================== stage 1: learned prior
enc = tc.GaussHead(len(tc.X), args.dz, args.width)
dec = tc.Decoder(args.dz, args.width)
r_noise = torch.nn.Parameter(torch.full((len(tc.X),), -2.0))   # sigma_x = s(x) exp(r): starts at 0.14 prior sd
LOG_S = tc.t(np.log(prior.s))


def log_s2():
    return 2 * (LOG_S + r_noise)


params = [*enc.parameters(), *dec.parameters(), r_noise]
opt = torch.optim.Adam(params, lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
hist, t0 = [], time.time()
for step in range(1, args.steps + 1):
    f = prior.truths(g, args.batch)
    mu, lv = enc(tc.t(prior.scale_f(f)))
    z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
    nll = tc.gauss_nll(tc.t(f), dec(z, tc.XT), log_s2()).mean()
    kl = tc.kl_diag(mu, lv).mean()
    loss = nll + min(1.0, step / args.warmup) * kl
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    hist.append((loss.item(), kl.item()))
    if step % 1000 == 0 or step == 1:
        print(f"stage 1 step {step:5d}  -ELBO {loss.item():10.2f}  KL {kl.item():6.2f}  {time.time() - t0:5.0f}s", flush=True)
tc.loss_figure([(h[0] - min(x[0] for x in hist) + 1, h[1]) for h in hist],
               ["-ELBO - min + 1", "KL"], f"{OUT}/loss.png")
torch.save(dict(enc=enc.state_dict(), dec=dec.state_dict(), r_noise=r_noise.detach(), args=vars(args)), f"{OUT}/model.pt")
for q in params:
    q.requires_grad_(False)

# check of the learned prior against the true one
with torch.no_grad():
    fz = dec(torch.randn(5000, args.dz), tc.XT).numpy()
sig_x = np.exp(0.5 * log_s2().numpy())
m_l = fz.mean(0)
S_l = np.cov(fz.T) + np.diag(sig_x**2)
pw = tc.w2(m_l[tc.EV], S_l[tc.EV, tc.EV], prior.m[tc.EV], prior.K[tc.EV, tc.EV])
sd_true = np.sqrt(np.diag(prior.K))
with torch.no_grad():
    mu_e, lv_e = enc(tc.t(prior.scale_f(prior.truths(g, 2000))))
    kl_per_dim = (-0.5 * (1 + lv_e - mu_e**2 - lv_e.exp())).mean(0).numpy()
_, Sp_typ = prior.posterior(prior.d_m)          # Sigma_post does not depend on D (linear-Gaussian)
sd_post = np.sqrt(np.clip(np.diag(Sp_typ), 0, None))
stage1 = [
    f"options: {vars(args)}", "",
    "== stage 1: learned prior vs true prior (eval grid) ==",
    f"W2^2 mean part {pw[0]:.3e}, cov part {pw[1]:.3e}   (true prior total variance {np.trace(prior.K[tc.EV, tc.EV]):.3e})",
    f"sd learned / sd true: median {np.median(np.sqrt(np.diag(S_l)) / sd_true):.3f}",
    f"KL per latent (nats; ~0 = unused): {np.array2string(kl_per_dim, precision=2)}",
    f"decoder residual sigma_x / exact posterior sd (data region): median "
    f"{np.median((sig_x / sd_post)[tc.EV][tc.DAT]):.3f}   (should be << 1: the residual is not in the ensemble)",
    "",
]
print("\n".join(stage1), flush=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

xe = tc.X[tc.EV]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
ft = prior.truths(g, 20)
for k in range(20):
    axs[0].plot(xe, ft[k, tc.EV], color="0.6", lw=0.7), axs[0].plot(xe, fz[k, tc.EV], color="C1", lw=0.7)
axs[0].set_title("draws: true prior (grey), learned prior (orange)", fontsize=9)
axs[1].plot(xe, np.sqrt(np.diag(S_l))[tc.EV] / sd_true[tc.EV], "C1", label="learned prior sd / true")
axs[1].plot(xe, sig_x[tc.EV] / sd_true[tc.EV], "C2", label="decoder residual sigma_x / true prior sd")
axs[1].plot(xe, sd_post[tc.EV] / sd_true[tc.EV], "C0", label="exact posterior sd / prior sd")
axs[1].axvspan(*tc.tp.DATA_REGION, color="0.9", zorder=0)
axs[1].set_yscale("log"), axs[1].legend(fontsize=7)
for ax in axs:
    ax.set_xscale("log"), ax.set_xlabel("x")
fig.tight_layout(), fig.savefig(f"{OUT}/prior_check.png", dpi=120), plt.close(fig)

# =============================================================================== stage 2: HMC in z
A_T = tc.t(tc.FK.T)
C_eff = tc.COV if args.no_marg else tc.COV + tc.FK @ np.diag(sig_x[tc.FIT] ** 2) @ tc.FK.T
L_eff_inv = tc.t(np.linalg.inv(np.linalg.cholesky(C_eff)))
XF = tc.XT[tc.FIT]
diag = {"acc": [], "rhat": []}


def potential(z, dw):
    """-log p(z | D) up to a constant, for z (n_d, n_c, dz) and whitened data dw (n_d, 40)."""
    nd, nc, dz = z.shape
    T = dec(z.reshape(-1, dz), XF) @ A_T                                   # (n_d n_c, 40) predictions
    r = (dw[:, None] - (T.reshape(nd, nc, -1) @ L_eff_inv.T))              # whitened residuals
    return 0.5 * (r**2).sum(-1) + 0.5 * (z**2).sum(-1)                      # (n_d, n_c)


def u_grad(z, dw):
    z = z.detach().requires_grad_(True)
    U = potential(z, dw)
    (gz,) = torch.autograd.grad(U.sum(), z)
    return U.detach(), gz


def hmc(dw, nd):
    nc, dz = args.chains, args.dz
    # 1. Adam from random starts
    z = torch.randn(nd, nc, dz).requires_grad_(True)
    o = torch.optim.Adam([z], lr=0.05)
    for _ in range(300):
        o.zero_grad()
        potential(z, dw).sum().backward()
        o.step()
    z = z.detach()
    mu, L = torch.zeros(nd, dz), torch.eye(dz).expand(nd, dz, dz).clone()
    log_eps = torch.full((nd, 1, 1), np.log(0.05))

    def to_z(u):
        return mu[:, None] + torch.einsum("dij,dcj->dci", L, u)

    def to_u(z_):
        return torch.linalg.solve_triangular(L, (z_ - mu[:, None]).transpose(1, 2), upper=False).transpose(1, 2)

    def iterate(u, U, gz, adapt, it):
        nonlocal log_eps
        eps = torch.exp(log_eps) * (0.8 + 0.4 * torch.rand(nd, 1, 1))   # jitter against periodic orbits
        gu = torch.einsum("dci,dij->dcj", gz, L)
        pm = torch.randn_like(u)
        H0 = U + 0.5 * (pm**2).sum(-1)
        un, pn = u.clone(), pm - 0.5 * eps * gu
        for lf in range(args.leapfrog):
            un = un + eps * pn
            Un, gzn = u_grad(to_z(un), dw)
            gun = torch.einsum("dci,dij->dcj", gzn, L)
            pn = pn - (eps if lf < args.leapfrog - 1 else 0.5 * eps) * gun
        H1 = Un + 0.5 * (pn**2).sum(-1)
        acc_p = torch.exp(torch.clamp(H0 - H1, max=0)).nan_to_num(0.0)
        acc = torch.rand_like(acc_p) < acc_p
        u = torch.where(acc[..., None], un, u)
        U = torch.where(acc, Un, U)
        gz = torch.where(acc[..., None], gzn, gz)
        if adapt:
            log_eps = log_eps + (acc_p.mean(1) - 0.75)[:, None, None] * 2.0 / np.sqrt(it + 5)
        return u, U, gz, acc_p

    U, gz = u_grad(z, dw)
    u = to_u(z)
    windows = [int(w) for w in args.windows.split(",")]
    for w in windows:                          # 2. warm-up windows with metric re-estimation
        keep = []
        for it in range(w):
            u, U, gz, _ = iterate(u, U, gz, True, it)
            if it >= w // 2:
                keep.append(to_z(u))
        zs = torch.cat(keep, 1)                # (n_d, n_c * w/2, dz)
        z = to_z(u)
        mu = zs.mean(1)
        Sz = torch.einsum("dki,dkj->dij", zs - mu[:, None], zs - mu[:, None]) / (zs.shape[1] - 1)
        L = torch.linalg.cholesky(Sz + 1e-6 * torch.eye(dz))
        u = to_u(z)
        log_eps = torch.full((nd, 1, 1), np.log(0.5))
    for it in range(args.tune):
        u, U, gz, _ = iterate(u, U, gz, True, it)
    out, accs = [], []
    for it in range(args.samples):             # 3. sampling
        u, U, gz, a = iterate(u, U, gz, False, it)
        out.append(to_z(u)), accs.append(a)
    zs = torch.stack(out, 2)                   # (n_d, n_c, S, dz)
    diag["acc"].append(torch.stack(accs).mean().item())
    diag["rhat"].append(split_rhat(zs.numpy()))
    return zs


def split_rhat(zs):
    """Split-Rhat per dataset and latent: (n_d, dz); zs (n_d, n_c, S, dz)."""
    S = zs.shape[2] // 2
    c = np.concatenate([zs[:, :, :S], zs[:, :, S:2 * S]], 1)          # (n_d, 2 n_c, S, dz)
    W = c.var(2, ddof=1).mean(1)
    B = S * c.mean(2).var(1, ddof=1)
    return np.sqrt(((S - 1) / S * W + B / S) / W)


def sample(d, n, chunk=100):
    """(n_d, 40) data -> (n_d, n, 150) PDFs from the latent posterior."""
    res = []
    for i in range(0, len(d), chunk):
        dc = d[i:i + chunk]
        zs = hmc(tc.t(dc) @ L_eff_inv.T, len(dc))          # data whitened by C_eff, as in potential()
        nd, nc, S, dz = zs.shape
        flat = zs.reshape(nd, nc * S, dz)
        pick = torch.stack([torch.randperm(nc * S)[:n] for _ in range(nd)])
        zp = torch.gather(flat, 1, pick[..., None].expand(nd, n, dz))
        with torch.no_grad():
            res.append(dec(zp.reshape(-1, dz), tc.XT).reshape(nd, n, -1).numpy())
        print(f"  HMC: {i + len(dc)}/{len(d)} datasets, acceptance {diag['acc'][-1]:.2f}, "
              f"Rhat max {diag['rhat'][-1].max():.3f}  {time.time() - t0:5.0f}s", flush=True)
    return np.concatenate(res)


t0 = time.time()
text = tc.evaluate(prior, sample, g, OUT, "latent HMC", args.n_test, args.n_members)
rh = np.concatenate([r.ravel() for r in diag["rhat"]])
hmc_lines = ["== stage 2: HMC diagnostics ==",
             f"acceptance {np.mean(diag['acc']):.3f};  split-Rhat median {np.median(rh):.3f}, "
             f"99% {np.quantile(rh, 0.99):.3f}, max {rh.max():.3f}  (want < 1.01-1.05)", ""]
text = "\n".join(stage1 + hmc_lines) + text
with open(f"{OUT}/summary.txt", "w") as fh:
    fh.write(text + "\n")
print("\n" + text)
print(f"\nwrote {OUT}")
