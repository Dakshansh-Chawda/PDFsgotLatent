"""
Conditional VAE (Sohn, Lee, Yan 2015) on the toy model: amortised posterior p(xf | D) in one forward pass.

Why not the VAE of vae_pdf_toy.py: there the encoder sees only D and the loss compares with the truth,
so the best q(z | D) concentrates on the posterior MEAN and the band width is set by sigma_rec, not by
the data. A conditional VAE is trained on the right likelihood, E_{(xf, D)} log p(xf | D), so its band
can be calibrated.

Three networks, all reading the data through one embedding e = E(C^{-1/2}(D - A m)):

    recognition   q(z | xf, D) = N(mu_q, sigma_q^2)     input (e, scaled xf)     -- training only
    prior         p(z | D)     = N(mu_p, sigma_p^2)     input e                  -- replaces N(0, I)
    decoder       p(xf | z, D) = N(f_theta(z, e; x), sigma_x^2)                  -- queried at any x

    loss = -E_q log N(xf; f_theta(z, e), sigma_x^2) + beta KL(q(z | xf, D) || p(z | D))   (the ELBO, beta = 1)

At test time: one D -> e -> z ~ p(z | D) -> f_theta(z, e; x): an ensemble of PDFs, no retraining.
The decoder sees D, so it can put the posterior mean in f_theta and use z only for what the data
leave open; sigma_x is the residual the latents do not capture (not in the ensemble unless --add-noise).

For the linear-Gaussian toy the exact answer has this form: xf | D = m_post(D) + B z, z ~ N(0, I),
with B B^T = Sigma_post the same for every D. The network has to find it from samples.

Run (vaepdf env):
    python cvae.py                       # d_z = 8; about 8 minutes on 2 threads
    python cvae.py --dz 4 --tag dz4
Outputs in results/cvae/<tag>/: summary.txt, bands.png, loss.png, model.pt
"""
import argparse
import time

import toy_common as tc  # noqa: I001  (first: fixes the thread count before numpy/torch load)
import numpy as np
import torch
from torch import nn

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dz", type=int, default=8, help="latent dimension (the posterior needs ~9 for 99%% of its variance)")
p.add_argument("--n-embed", type=int, default=32, help="size of the data embedding e")
p.add_argument("--beta", type=float, default=1.0, help="KL weight; 1 is the ELBO, anything else is not calibrated")
p.add_argument("--warmup", type=int, default=2000, help="KL annealing steps")
p.add_argument("--steps", type=int, default=8000)
p.add_argument("--batch", type=int, default=128, help="fake universes per step (fresh every step)")
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--width", type=int, default=64)
p.add_argument("--add-noise", action="store_true", help="add the decoder residual sigma_x to the members")
p.add_argument("--prior-ell", type=float, default=1.5)
p.add_argument("--prior-sd", type=float, default=0.3)
p.add_argument("--n-test", type=int, default=200)
p.add_argument("--n-members", type=int, default=500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None)
args = p.parse_args()

torch.manual_seed(args.seed)
g = np.random.default_rng(args.seed)
prior = tc.Prior(args.prior_ell, args.prior_sd)
OUT = tc.outdir("cvae", args, args.tag or f"dz{args.dz}_b{args.beta:g}")


class CVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = tc.mlp(tc.tp.N_DAT, args.n_embed, args.width)
        self.recog = tc.GaussHead(args.n_embed + len(tc.X), args.dz, args.width)
        self.prior = tc.GaussHead(args.n_embed, args.dz, args.width)
        self.dec = tc.Decoder(args.dz + args.n_embed, args.width)
        self.r_noise = nn.Parameter(torch.full((len(tc.X),), -2.0))   # sigma_x = s(x) exp(r)
        self.register_buffer("log_s", tc.t(np.log(prior.s)))

    def log_s2(self):
        return 2 * (self.log_s + self.r_noise)

    def loss(self, f, d):
        e = self.embed(tc.t(prior.whiten_d(d)))
        mu_q, lv_q = self.recog(torch.cat([e, tc.t(prior.scale_f(f))], -1))
        mu_p, lv_p = self.prior(e)
        z = mu_q + torch.exp(0.5 * lv_q) * torch.randn_like(mu_q)
        nll = tc.gauss_nll(tc.t(f), self.dec(torch.cat([z, e], -1), tc.XT), self.log_s2()).mean()
        kl = tc.kl_diag(mu_q, lv_q, mu_p, lv_p)
        return nll, kl.mean(), kl_per_dim(mu_q, lv_q, mu_p, lv_p)

    @torch.no_grad()
    def sample(self, d, n):
        """(n_d, 40) -> (n_d, n, 150): z ~ p(z | D), decoded on the full grid."""
        nd = len(d)
        e = self.embed(tc.t(prior.whiten_d(d)))
        mu_p, lv_p = self.prior(e)
        z = mu_p[:, None] + torch.exp(0.5 * lv_p)[:, None] * torch.randn(nd, n, args.dz)
        c = torch.cat([z, e[:, None].expand(nd, n, -1)], -1).reshape(nd * n, -1)
        f = self.dec(c, tc.XT).reshape(nd, n, -1)
        if args.add_noise:
            f = f + torch.exp(0.5 * self.log_s2()) * torch.randn_like(f)
        return f.numpy()


def kl_per_dim(mu_q, lv_q, mu_p, lv_p):
    return (0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) * torch.exp(-lv_p) - 1)).mean(0)


model = CVAE()
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
hist, t0 = [], time.time()
for step in range(1, args.steps + 1):
    f, d = prior.universes(g, args.batch)
    nll, kl, _ = model.loss(f, d)
    loss = nll + args.beta * min(1.0, step / args.warmup) * kl
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    hist.append((loss.item(), kl.item()))
    if step % 1000 == 0 or step == 1:
        print(f"step {step:5d}  -ELBO {loss.item():10.2f}  KL {kl.item():6.2f}  {time.time() - t0:5.0f}s", flush=True)
lo = min(h[0] for h in hist)
tc.loss_figure([(h[0] - lo + 1, h[1]) for h in hist], ["-ELBO - min + 1", "KL(q || p(z|D))"], f"{OUT}/loss.png")
torch.save(dict(model=model.state_dict(), args=vars(args)), f"{OUT}/model.pt")
model.eval()

# diagnostics: which latents carry information, and how big the residual is compared with the posterior
with torch.no_grad():
    f, d = prior.universes(g, 2000)
    _, _, kld = model.loss(f, d)
    sig_x = torch.exp(0.5 * model.log_s2()).numpy()
_, Sp_typ = prior.posterior(prior.d_m)          # Sigma_post does not depend on D (linear-Gaussian)
sd_post = np.sqrt(np.clip(np.diag(Sp_typ), 0, None))
head = [
    f"options: {vars(args)}", "",
    "== training diagnostics ==",
    f"KL(q || p) per latent (nats; ~0 = unused): {np.array2string(kld.numpy(), precision=2)}",
    f"decoder residual sigma_x / exact posterior sd (data region): median "
    f"{np.median((sig_x / sd_post)[tc.EV][tc.DAT]):.3f}"
    + ("   (added to the members)" if args.add_noise else "   (should be << 1: not in the ensemble)"),
    "",
]
text = tc.evaluate(prior, model.sample, g, OUT, "CVAE", args.n_test, args.n_members)
text = "\n".join(head) + text
with open(f"{OUT}/summary.txt", "w") as fh:
    fh.write(text + "\n")
print("\n" + text)
print(f"\nwrote {OUT}")
