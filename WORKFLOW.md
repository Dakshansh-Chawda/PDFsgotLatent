# PDFsgotLatent — workflow, ideas and where things stand

*Working notes for the project "Learning interpretable latent representations of proton structure"
([PDFsgotLatent.pdf](PDFsgotLatent.pdf)). Written 2026-12-14 from a read-only pass over
`../nnpdf`, `../bayesian-pdf-toy` and this folder. Nothing was run to produce it; every number quoted
below comes from files already stored in `results/` or in notebook outputs.*

---

## 0. The three layers in one picture

```
 ../nnpdf  (real machinery)          ../bayesian-pdf-toy  (toy of the machinery)      PDFsgotLatent  (this project)
 ───────────────────────────         ─────────────────────────────────────────        ─────────────────────────────
 ~4600 data, ~80 datasets            40 observables                                  imports the toy's FK, C, grids,
 FK tables (ndat × 14 fl × ~50 x)    FK = 40 Gaussian kernels in ln x (40 × 50)      level-1 datasets and estimators
 8 fitted flavours, sum rules,       1 flavour, xf only                              ──────────────────────────────
 positivity, t0 covariance           C = 3% uncorr + 2% fully corr                   + a Gaussian-process prior
 NN x ↦ f(x), MC replicas            NN (x, ln x) → 25 → 20 → 1, same protocol        ("fake universes")
 (n3fit)                             MC replicas, ensembles, BNNs (paper)            + exact posterior (linear-Gaussian)
                                                                                     + VAE / CVAE / latent-HMC
```

* **NNPDF** solves a *linear inverse problem*: data `D = FK · f + ε`, with `ε ~ N(0, C)`.
* **bayesian-pdf-toy** keeps exactly that structure (linear FK, correlated Gaussian noise, the n3fit
  training protocol) but with 1 flavour and 40 observables, so a fit takes seconds. Rule of thumb from the
  user: *if it fails in the toy it will fail in NNPDF; if it works in the toy it still has to be shown in NNPDF.*
* **PDFsgotLatent** asks: instead of fitting `f` replica by replica, can an encoder–decoder map
  `D → z (a few numbers) → f(x)` and give the PDF **and its uncertainty** in one forward pass, with latents
  that mean something physically?

---

## 1. NNPDF in the amount of detail this project needs

Reference: NNPDF4.0, arXiv:2109.02653. Code: `../nnpdf` (n3fit + validphys).

### 1.1 The physics problem

* PDFs `f_a(x, Q0)` are parametrised at the input scale `Q0 = 1.65 GeV`. Evolution to the scale of each
  measurement (DGLAP) and the partonic cross sections are precomputed and folded into **FK tables**.
* Theory prediction for data point `i` (DIS; hadronic observables are bilinear, `FK_{iabαβ} f_a(x_α) f_b(x_β)`):

  ```
  T_i[f] = Σ_{a,α} FK_{iaα} f_a(x_α, Q0)          (Eq. 1 of the notes)
  χ² = (D − T)ᵀ C⁻¹ (D − T)                      (t0 covariance in the fit, experimental for reporting)
  ```
  So the problem is linear in `f` for DIS and quadratic for hadron–hadron data. The notes write
  `A ≡ FK` and treat it as linear (Eq. 2); that is exact in the toy and an approximation for DY/LHC data.
* The FK tables live on an x-grid of ≲ 50 points per dataset and in the **14-flavour evolution basis**
  (γ, Σ, g, V, V3, V8, V15, V24, V35, T3, T8, T15, T24, T35). The network fits **8** combinations
  (Σ, g, V, V3, V8, T3, T8, c⁺ = T15 in the "evolution" fitting basis); the rest are fixed by them.

### 1.2 The n3fit fit, end to end

Checkout: branch `Bayesian_NNPDF` (line numbers approximate). Paths are relative to `../nnpdf`.

1. **Runcard** (e.g. `n3fit/runcards/examples/OTHERS/nnpdf40-like.yml`). It sets the following:
   * `dataset_inputs`, `theoryid` (selects the FK tables) and `t0pdfset`;
   * the seeds `trvlseed`, `nnseed` and `mcseed`, and `genrep: true` (pseudodata on);
   * `parameters`: nodes `[25, 20, 8]`, tanh, Nadam, 17000 epochs, `stopping_patience`, and the positivity and integrability multipliers;
   * `fitbasis: EVOL`, with per-flavour preprocessing ranges for α and β.
2. **Config and entry point.** `n3fit/src/n3fit/scripts/n3fit_exec.py` (`N3FitConfig`, a validphys/reportengine
   `Config`) calls `performfit` in `n3fit/src/n3fit/performfit.py`. Run as `n3fit runcard.yml <replica_id>`.
3. **Data.**
   * `validphys2/src/validphys/n3fit_data.py:fitting_data_dict` builds, for each experiment, the central values, `invcovmat`, `invcovmat_vl` and the training/validation masks (`replica_trvlseed`, `replica_validation_mask`).
   * The covariances are in `validphys/covmats.py`: t0 in `dataset_inputs_t0_exp_covmat`, experimental in `covmat_from_systematics`.
   * FK tables are loaded through `n3fit_data_utils.py` → `FKTableData.get_np_fktable()` (`coredata.py`), with `pineparser.pineappl_reader` as the parser.
4. **Model** (`n3fit/src/n3fit/model_gen.py:generate_pdf_model` → `_pdfNN_layer_generator`, `_generate_nn`).
   * The network takes `(x, ln x)` and outputs 8 numbers per x.
   * Preprocessing: `layers/preprocessing.py` multiplies by `x^{1−α}(1−x)^β`, with α and β drawn from the runcard ranges for each replica.
   * `nn_subtracted` subtracts the network value at x = 1.
   * Sum rules: `msr.py` normalises Σ, g and the valences by integrals on a separate integration grid.
   * Basis rotation: `layers/rotations.py` maps the fitted 8 flavours to the 14-flavour FK basis (`FlavourToEvolution`, `FkRotation`).
5. **Convolution T = FK ⊗ f** (`layers/observable.py`).
   * DIS (`layers/DIS.py`): `einsum('brxf, nxf -> brn', pdf, fk)`, after padding the table to 14 flavours with `pad_fk`.
   * Hadronic (`layers/DY.py`): two einsums over `(x1, f1, x2, f2)`.
   * The same calculation in plain numpy, outside n3fit, is `validphys/convolution.py` (`central_predictions`, `fk_predictions`).
6. **Loss** (`layers/losses.py`): `LossInvcovmat` (χ²) on the training mask, `LossPositivity` (elu penalty with a growing Lagrange multiplier) and `LossIntegrability`. `model_trainer.py:ModelTrainer` assembles everything. It evaluates the PDF once on the union of all FK x-grids and splits the result per dataset.
7. **Stopping** (`stopping.py:Stopping`): monitors the validation χ² with patience, restores the best weights and records whether positivity passed.
8. **Output and post-processing.**
   * `io/writer.py` writes `replica_N/*.exportgrid`: the 14 LHA flavours at Q0 on a fixed 196-point `XGRID` from 1e-9 to 1.
   * `evolven3fit` runs EKO (DGLAP) and produces LHAPDF grids.
   * `validphys/scripts/postfit.py` vetoes bad replicas, builds replica 0 (the mean) and writes the final LHAPDF set.

**Local additions on this branch** (the BNN paper's n3fit side). None of these contain VAE or latent code.
* `VBDense` and `CorrelatedLowRankVBDense` in `backends/keras_backend/base_layers.py`, and a RealNVP flow posterior.
* `LossKL` and `LossRepulsion`, `BayesianPreprocessing`, `bayesian_settings.py`.
* `bnn_wrapper.py` and `bnn_inference.py`, which draw pseudo-replicas from a trained BNN.
* MC-dropout inference and assembly (`mc_dropout_*.py`, `submit_mc_dropout_pipeline.sh`, `slurm/`).
* `job_scripts/`: SLURM wrappers for setupfit → n3fit → evolven3fit/postfit → comparefits.
* `validphys/shapley/`: Shapley values of kinematic regions.
* `pycompressor/`: an untracked copy of the N3PDF compressor, including the GAN enhancement in `postgans.py`. Step 4 of the plan uses it.
* `n3fit/src/n3fit/CLAUDE.md`: a detailed architecture note for the BNN work.

**Code that this project can reuse when moving from the toy to NNPDF:**
* PDF replicas on a grid:
  * `validphys/gridvalues.py:grid_values(pdf, flmat, xmat, qmat)` returns an array of shape (replicas, flavours, x, Q).
  * `pdfgrids.xplotting_grid` returns grids in any basis, e.g. evolution.
  * `lhio.load_all_replicas` reads LHAPDF replica sets.
  * The `.npz` files written by `mc_dropout_inference.py` are already a "replicas × x × 14" tensor.
* FK tables without running a fit: `Loader().check_dataset(name, theoryid=…).fkspecs` → `load_fktable` → `.with_cuts(...).get_np_fktable()`.
* The full fitting data (data, covariances, FK tables), built without running a fit: `bnn_inference.py:_reconstruct_training_data`. This is enough to compute the χ² of decoded PDFs.
* Predictions for any PDF: `validphys.convolution.predictions`.

### 1.3 Where the uncertainty comes from: Monte Carlo replicas

* Level-0/1/2 language (closure tests, also used by the toy):
  * **L0** `D0 = FK · f_true` (no noise),
  * **L1** `D1 = D0 + ε`, `ε ~ N(0, C)` — "the one experiment we have",
  * **L2** `D(k) = D1 + ε(k)` — one pseudodata replica per fit.
* Each replica k is fitted *independently*: own L2 pseudodata, own training/validation split (≈75/25),
  own preprocessing exponents drawn from a range, own seed, early stopping on its validation χ².
  `postfit` vetoes bad replicas. The ensemble of ~100–1000 replicas **is** the PDF set: central value = mean,
  uncertainty = standard deviation (or 68% CL) over replicas.
* Consequence for this project: an NNPDF uncertainty costs N full trainings. The VAE promise (Step 3.3 of
  the notes) is "one forward pass → an ensemble"; the toy shows this is only true if the training objective is
  the right one (§4).

---

## 2. bayesian-pdf-toy — the toy of the machinery

Paper: *Bayesian Uncertainties in Neural Network PDF Fits* (Carrazza, Chawda, Forte, Winterhalder).
Everything in `toypdf/` is written once and run on TF and PyTorch (`backend_tf.py`, `backend_torch.py`)
with a numpy reference (`reference.py`) and equivalence tests (`tests/`).

### 2.1 The problem (`toypdf/problem.py`)

| piece | toy | NNPDF analogue |
|---|---|---|
| truth (L0 law) | `xf = 1.5 x^0.4 (1−x)^3 (1 + 3√x − 2x)` | the "true" PDF of a closure test |
| fit grid `X_FIT` | 30 log points in [1e-5, 0.1) + 20 linear in [0.1, 0.9] = 50 | FK x-grid |
| eval grid `X_EVAL` | 100 log points in [1e-5, 0.9] | plotting / scoring grid |
| FK table `fk_table()` | 40 × 50: Gaussian bumps in ln x (width 0.35) centred log-uniformly in the **data region** [1e-3, 0.6], × Δln x | FK tables (ndat × fl × x) |
| covariance `C` | 3% uncorrelated + 2% fully correlated (built from D0) | experimental / t0 covariance |
| data | `make_problem(seed)` → `d0`, `d1` (L1), `member_data(.., "L2")` (L2) | pseudodata |
| network | input (x, ln x) → dense(25, tanh) → dense(20, tanh) → output (1 flavour) | n3fit default architecture |
| preprocessing | `xf = x^a [NN(x) − NN(1)]`, `a ~ U(0.2, 0.8)` per member | x^{1−α}(1−x)^β, exponents per replica |
| split | 75/25 per member (`own`) or shared (`common`) | tr/vl split per replica |
| stopping | per-member patience on validation χ² (17000 steps, patience 1700, lr 2.6e-3) | n3fit stopping |

Regions used everywhere in scoring (`REGIONS`): `dat` (1e-3 < x < 0.6), `ext` (x < 1e-4, small-x
extrapolation), `lgx` (x > 0.6, large-x extrapolation).

### 2.2 The methods (`layers.py`, `losses.py`, `config.py`)

| method | config name | what it does |
|---|---|---|
| MC replicas (the NNPDF method) | `ens_L2_exp-own_split-own_b0` | 40 deterministic nets, each on its own L2 replica |
| deep ensemble | `ens_L1_exp-common_split-common_b0` | 40 nets on the same L1 data |
| repulsive ensemble | `ens_L1_exp-own_split-own_b1` | + RBF-kernel repulsion between members in function space |
| single BNN | `bnn_mf`, `bnn_corr`, `bnn_gmm` | variational output layer (mean-field / low-rank / mixture), loss E_q[χ²]/2 + KL |
| multi-chain BNN | `chains3_…`, `chains10_…` | M independent variational fits, pooled |

Only the **last layer** is variational, as in n3fit's `VBDense`. `docs/n3fit_correspondence.md` lists what is
identical to n3fit's `Bayesian_NNPDF` branch and four n3fit choices that differ (local-reparameterisation
noise per x-point, cyclic KL schedule, init at prior width, noisy validation monitor) — together they widen the
band ~3× and worsen χ². Worth knowing because the same "per-x-point independent noise" trap applies to any
latent model whose noise is not coherent across x.

### 2.3 The estimators (`metrics.py`) — the common yardstick

Per L1 dataset, then averaged over seeds 0–7:

* `B = (T̄ − D0)ᵀ C⁻¹ (T̄ − D0)/N` — bias of the mean prediction w.r.t. the **truth's** data,
* `V = ⟨(T − T̄)ᵀ C⁻¹ (T − T̄)⟩/N` — variance of the ensemble in data space, `φ = √V`,
* **`R_bv = √(⟨B⟩/⟨V⟩)`** — 1 = band as big as the actual error; > 1 overconfident; < 1 conservative,
* `ξ` — 1σ coverage of the truth in the eigenbasis of C (ideal 0.68),
* CRPS / truth and 1σ coverage on the PDF grid per region (`cov_dat`, `cov_ext`, `cov_lgx`).

Headline numbers in `results/summary.txt` (TF, 8 datasets): MC replicas `R_bv = 0.74`, ξ = 0.83,
`cov_dat = 0.84` (slightly conservative); plain deep ensemble `R_bv = 2.64` (far too narrow); `bnn_mf`
`R_bv = 1.31`; `chains10` `R_bv = 0.79`.

`PDFsgotLatent/toy_common.evaluate` calls the same `score()` so every latent model lands in this table.

---

## 3. PDFsgotLatent — the idea (from PDFsgotLatent.pdf)

### 3.1 Core equations

```
D ──encoder q_φ(z|D)──▶ z ∈ R^{d_z} ──decoder f_θ(z; x, a)──▶ f_a(x)                      (Eq. 3)

L(θ,φ) = E_{z~q_φ(z|D)} Σ_{a,x} [f_θ(z;x,a) − f_a^true(x)]²  +  β KL[q_φ(z|D) ‖ N(0,I)]    (Eq. 4)
```

* The decoder is **queried at a coordinate** `(x, flavour)` (Lucie-Smith et al. halo-profile architecture),
  so all information about the PDF must pass through the few numbers `z` → interpretability.
* "Same variational machinery as the BNN" = the variational distribution sits on `z` instead of on the weights.

### 3.2 The plan (Steps 0–8) and what exists for each

| step | content | status in this folder |
|---|---|---|
| 0 | reading list A–H | — |
| 1.1 | minimal VAE on MNIST, then 1D curves | **done**: `01_Variational_AutoEncoder.ipynb`, `vae-toy.py` (heavily commented MNIST VAE), `results/{reconstruction,sample}_*.png` |
| 1.2 | linear VAE = probabilistic PCA, check closed form | **not done** |
| 1.3 | linear inverse problem with exact posterior, score with W2 (Eqs. 5–6) | **done, on the bayesian-pdf-toy FK** (not a random A): `toy_common.Prior.posterior`, `w2` |
| 1.4 | reproduce posterior collapse, fix with KL annealing | annealing implemented everywhere; the deliberate collapse is left as "things to try" in notebook 02 |
| 2 | fake universes `D(k) = FK f(k) + ε(k)` (Eq. 7) | **done in the toy**: GP prior on xf (§3.3) |
| 3 | first VAE-NNPDF model, scan d_z, β | **done in the toy** (`vae_pdf_toy.py`, notebook 02) → found to be *uncalibrated* (§4) |
| — | conditional VAE (reading list D) | **done in the toy**: `cvae.py` |
| 4 | VAE vs GAN via pycompressor | not started (`../nnpdf/pycompressor` exists) |
| 5 | physics validation (sum rules, positivity, closure coverage) | closure coverage in the toy only |
| 6.1 | latent traversals | **done in the toy** (`traversals.png`, notebook 02 Step 10) |
| 6.2–6.4 | mutual information (KSG), data→latent sensitivity `S_{i,D}` | not started |
| 7 | decoder as explicit prior, HMC in latent space (Eq. 10) | **done in the toy**: `latent_mcmc.py` |
| 8 | events via masked particle modelling | outlook |

### 3.3 The toy set-up used by every script here (`toy_common.py`)

* **Reused unchanged** from `../bayesian-pdf-toy` (added to `sys.path`): `fk_table()` (A, 40 × 50), the
  covariance C (`make_problem(0)["cov"]`, same for every dataset), `X_FIT`/`X_EVAL` (glued into one
  150-point array `X`: first 50 fit points, then 100 eval points, the order `score()` expects), the L1
  datasets of seeds 0–7, and `metrics.score`.
* **New: the prior = the family of fake truths** (Step 2):
  ```
  xf ~ N(m, K),   K(x,x') = s(x) s(x') exp(−(ln x − ln x')² / 2ℓ²),   s = 0.3 m,  ℓ = 1.5
  m(x) = 1.6 x^0.4 (1−x)^3 (1 + 2√x − 1.5x)          (deliberately ≠ toy truth; truth is a 0.8σ draw)
  ```
  `D(k) = A xf(k)_fit + ε(k)` with the toy C. Fresh batch every step → infinite data, no overfitting.
* **New: the exact answer.** Gaussian prior + linear A + Gaussian noise ⇒ Gaussian posterior,
  `m_post = m + G(D − A m)`, `Σ_post = K − G H K`, `G = K Hᵀ(H K Hᵀ + C)⁻¹`, with `H = [A | 0]` on all 150
  points. Note **Σ_post does not depend on D** here (a property of the linear-Gaussian toy, not of NNPDF).
* **Inputs are whitened**: data as `C^{-1/2}(D − A m)` (unit-variance noise), PDFs as `(f − m)/s`.
* **Decoder** `f(c; x) = x^0.4 (1−x)^3 · MLP(c, x, ln x/ln 1e-5)`: fixed NNPDF-style preprocessing, queried
  per x; `c` = `z` (VAE, latent prior) or `(z, embedding of D)` (CVAE).
* **Scoring** `evaluate()`: (1) 200 held-out fake universes vs the exact posterior — W2² split into mean and
  covariance parts, the scale W2²(prior→posterior), median `sd_method/sd_exact` in the data region, 1σ coverage
  of the truth; (2) the 8 bayesian-pdf-toy datasets with the paper's estimators, method vs exact posterior.
  Writes `summary.txt` and `bands.png`.

---

## 4. Notebook `02_VAE_on_toy_PDF.ipynb` (= `vae_pdf_toy.py`, step by step)

This is the notebook to understand first. It was rewritten on 2026-12-14 as a simpler VAE followed by a
step-by-step CVAE. Its sections:

1. **Setup**: 2 CPU threads; `toypdf` is imported from `../bayesian-pdf-toy`.
2. **Toy problem**: `X` has 150 points (`FIT` = the first 50, `EV` = the last 100). `FK` is 40 × 50. The data are
   `d1` of seed 0, with covariance `COV`.
3. **Fake universes**: GP prior with a 30 % width and ℓ = 1.5 in ln x. *Difference from the scripts:* here the prior
   mean `M0` is **exactly the toy truth**, whereas `toy_common` deliberately uses a different mean.
4. **Model**: the encoder is an MLP 40 → 64 → 64 → (μ, log σ²) with `DZ = 4`. The decoder is queried one x at a
   time on (z, x, ln x/ln 1e-5) and multiplied by `x^0.4(1−x)^3`. The input data are whitened with `L_C`.
5. **Loss**: `Σ_x (f̂ − f_true)²/2σ_rec² + β KL`, with σ_rec = 0.01 and β = 1. The notes' `2σ_rec² = 1` gives
   posterior collapse.
6. **Training**: 4000 steps × 128 fresh universes, KL warm-up over 1000 steps, cosine LR.
7. **Use**: one `D` → 500 z samples → 500 PDFs, compared with the exact GP-regression posterior.
8. **Latent traversals.**
9. **What we learned**: the band is set by σ_rec, not by the data (§5.1).
10. **The fix: CVAE, in the notebook itself.**
    * §10.1–10.3 give the idea, the three networks and the ELBO derivation. They show why maximising
      `E log p(xf|D)` over the joint makes the true posterior the optimum (only with β = 1).
    * Code: embedding 40 → 32, `recog(e, (xf−M0)/0.3M0)`, `prior_net(e)`, and a decoder on (z, e, x). There is a
      key change from `cvae.py`: the **decoder outputs `M0 + 0.3·M0·NN`**, i.e. the deviation from the prior mean
      in units of the prior sd. σ_x is learned, `DZ_C = 8`, and training runs 12 000 steps.
    * Results (stored outputs, 100 fresh universes):

      | | 1σ coverage | width / exact |
      |---|---|---|
      | VAE | 0.029 | 0.082 |
      | **CVAE** | **0.627** | **1.184** |
      | exact | 0.689 | 1.000 |

      σ_x / exact sd = **0.68** in the data region, against 2.46 for `cvae.py`. So the decoder reparameterisation
      plus longer training fixes most of the excess width.
    * §10.9 lists things to try: number of steps, `DZ_C = 2`, β ≠ 1, no warm-up, KL per latent.

---

## 5. Results so far and what they mean

### 5.1 Key conceptual finding: Eq. 4 as written gives the right *centre* but not the right *band*

For a fixed `D` there are many compatible truths (that *is* the posterior). With the encoder seeing only `D`
and the loss comparing to the truth,

```
E_{f|D} ‖f_θ(z) − f‖² = ‖f_θ(z) − m_post(D)‖² + tr Σ_post      (second term independent of z)
⇒ q*(z|D) ∝ N(z;0,I) · exp[−‖f_θ(z) − m_post(D)‖² / 2σ_rec²]   (β = 1)
```

`Σ_post` drops out: the decoder aims at the posterior **mean**, and the band width is set by `σ_rec` and the
decoder geometry, not by the data. Training longer does not help — it is the objective. Measured with
`vae_pdf_toy.py` (d_z = 4, 6000 steps):

| σ_rec | sd_VAE / sd_exact | 1σ coverage (exact: 0.685) | encoder σ per latent |
|---|---|---|---|
| 0.003 | 0.012 | 0.011 | 0.001–0.011 |
| 0.01  | 0.159 | 0.041 | 0.01–0.03 |
| 0.03  | 0.650 | 0.139 | 0.04–0.46 |

**Implication for the NNPDF plan:** Step 3.3 ("ensemble with uncertainty in one forward pass") cannot rest on
Eq. 4. It needs either the conditional VAE or the decoder-as-prior + MCMC route (Step 7), both below.

### 5.2 The two fixes (`cvae.py`, `latent_mcmc.py`)

**Conditional VAE** (Sohn et al. 2015) — trained on the right likelihood `E log p(xf | D)`:

* embedding `e = E(C^{-1/2}(D − A m))` (32 numbers) shared by three nets:
  recognition `q(z | xf, D)` (training only), learned prior `p(z | D)` (replaces N(0, I)), decoder
  `p(xf | z, D) = N(f_θ(z, e; x), σ_x²)` with a learned per-x residual σ_x.
* loss = −E_q log N(xf; f_θ, σ_x²) + β KL(q(z|xf,D) ‖ p(z|D)), β = 1 (anything else is not calibrated).
* test: `D → e → z ~ p(z|D) → f_θ(z, e)`, one forward pass. The exact toy answer has the form
  `m_post(D) + B z` with `B Bᵀ = Σ_post`, so the net must learn a mean shift and a fixed spread.

**Decoder as explicit prior + HMC** (Step 7, Holden–Pereyra–Zygalakis template):

* Stage 1: unconditional VAE on truths only (no data): learned prior `xf = f_θ(z) + η`, `z ~ N(0,I)`,
  `η ~ N(0, σ_x²)`. `prior_check.png` compares it with the true GP prior.
* Stage 2: per dataset, sample `p(z|D) ∝ N(D; A f_θ(z), C_eff) N(z; 0, I)` with
  `C_eff = C + A diag(σ_x²) Aᵀ` (residual integrated out exactly since A is linear). Batched HMC: 8 chains,
  Adam to the bulk, three warm-up windows with dense-metric re-estimation (Stan-like), step size tuned to
  ~75 % acceptance, split-R̂ check.
* No circularity: the decoder never saw the data it is applied to. Gap to the exact posterior = error of the
  learned prior; gap between CVAE and HMC = amortisation error.

### 5.3 Comparison table (stored `results/*/summary.txt`)

Held-out fake universes, eval grid, vs exact posterior (W2² prior→posterior ≈ 1.83–1.92 for scale):

| method | d_z | W2² mean | W2² cov | sd / sd_exact (dat) | 1σ coverage (exact ≈ 0.68) |
|---|---|---|---|---|---|
| VAE, σ_rec = 0.01 | 4 | 0.058 | 0.0087 | 0.16 | 0.04 |
| VAE, σ_rec = 0.03 | 4 | 0.053 | 0.0056 | 0.65 | 0.14 |
| **CVAE** | 8 | **0.013** | 0.0074 | 1.64 (10–90 %: 1.36–2.09) | **0.67** |
| **latent HMC** | 8 | 0.015 | **0.0041** | 1.53 (1.44–1.62) | 0.56 |

Toy datasets 0–7 (paper estimators):

| method | R_bv | φ | ξ | χ²/N | cov dat / ext / lgx |
|---|---|---|---|---|---|
| VAE σ_rec 0.01 | 0.78 | 0.67 | 0.84 | 0.97 | 0.70 / 0.45 / 0.00 |
| CVAE | 0.57 | 1.25 | 0.86 | 1.22 | 0.79 / 1.00 / 0.25 |
| latent HMC | 0.47 | 0.90 | 0.97 | 0.88 | 0.82 / 0.41 / 0.25 |
| exact posterior | 0.90 | 0.40 | 0.74 | 0.78 | 0.72 / 1.00 / 0.56 |
| *(MC replicas, bayesian-pdf-toy)* | *0.74* | *0.52* | *0.83* | *0.81* | *0.84 / 0.78 / —* |

Reading:

* Both fixes move the central value ~4× closer to the exact one and give bands of the right **order**, but
  **~1.5–1.6× too wide in the data region** (R_bv < 1: conservative). A plausible common cause, flagged by the
  scripts' own diagnostics: the decoder residual `σ_x` is **2.5× (CVAE) and 2.9× (HMC) the exact posterior sd**
  in the data region, while the scripts say it should be ≪ 1. In the HMC this residual is folded into `C_eff`,
  which inflates the effective data noise and so the band; in the CVAE it means the latents describe the truths
  less precisely than the data constrain them. Shrinking σ_x (more capacity / steps, larger d_z; the GP needs
  ~7–9 latents for 99–99.9 % of its variance) is the obvious next knob.
* Latent HMC: acceptance 0.77, split-R̂ median 1.009 but 99 % quantile 2.46, max 3.6 → some datasets/latents
  did not mix (possibly multimodal in z, which the notes anticipate: "run multiple chains").
* The coverage of the HMC (0.56) is lower than its width suggests: bias of the learned prior
  (stage-1 W2² mean part 0.065 against a total prior variance of 1.0) and the extrapolation regions.

---

## 6. From the toy to NNPDF: what changes

| ingredient | toy (here) | NNPDF version |
|---|---|---|
| A | 40 × 50, linear | per-dataset FK tables, ~4600 points, 14 flavours × ≲50 x; **bilinear** for hadronic data |
| C | fixed 3 %+2 % | experimental + t0 covariance, `C^{-1/2}` whitening of a 4600-vector |
| prior / fake universes | GP on one xf | NNPDF4.0 replicas + deformations respecting sum rules and positivity (Step 2.2); the family **is** the prior — check by widening it |
| exact answer | closed form | none → closure tests on held-out fake universes (Step 5.3) |
| decoder output | 1 flavour, fixed `x^0.4(1−x)^3` | 8 fitted flavours, preprocessing `x^{1−α}(1−x)^β` per flavour, sum-rule normalisation (could be built in: "physics-informed decoder") |
| Σ_post | independent of D | depends on D (positivity, non-linearity) — the CVAE prior net must learn this |
| replicas as data (Step 4) | — | `pycompressor` loads 1000-replica NNPDF4.0 on a fixed x-grid at Q0 |

---

## 7. Files and how to run (for later — nothing was run for these notes)

| file | role |
|---|---|
| `PDFsgotLatent.pdf` | plan, equations, reading list, milestones |
| `01_Variational_AutoEncoder.ipynb`, `vae-toy.py` | Step 1.1: VAE on MNIST (learning PyTorch/VAE) |
| `02_VAE_on_toy_PDF.ipynb` | Steps 1.3/2/3/6.1 on the toy, pedagogical; same as `vae_pdf_toy.py` |
| `vae_pdf_toy.py` | standalone script of the plain VAE (self-contained; predates `toy_common.py`, float32) |
| `toy_common.py` | shared toy pieces (prior, exact posterior, `Decoder`, `GaussHead`, `w2`, `evaluate`), float64 |
| `cvae.py` | conditional VAE |
| `latent_mcmc.py` | learned prior + HMC in z |
| `results/pdf_toy/dz4_b1_s{0.003,0.01,0.03}/` | σ_rec scan of the plain VAE |
| `results/cvae/dz8_b1/`, `results/latent_mcmc/dz8/` | the two fixes, d_z = 8 |
| `test.ipynb` | unrelated scratch (1D regression of x^2.5 in PyTorch) |

Run notes from the docstrings: needs torch, numpy, matplotlib (the `vaepdf` conda env); `VAE_THREADS`
(default 2) sets threads and must be set before numpy/torch load; scripts import `../bayesian-pdf-toy` by
relative path, so the folder layout `NNPDF_code/{bayesian-pdf-toy,PDFsgotLatent}` must be kept.

```
python vae_pdf_toy.py --dz 4 --sigma-rec 0.01       # few min
python cvae.py --dz 8                               # ~8 min, 2 threads
python latent_mcmc.py --dz 8                        # ~15-20 min
```

---

## 8. Open questions / next steps suggested by the toy

1. **Calibrate the CVAE / HMC band**: drive σ_x below the posterior sd (wider/deeper decoder, more steps,
   d_z scan 8 → 12/16), then recheck sd ratio ≈ 1 and coverage ≈ 0.68. Investigate the R̂ outliers.
2. **Step 1.2** (linear VAE = PPCA) is still open and is the cleanest unit test of the training code.
3. **Prior sensitivity**: widen `--prior-sd` / change `--prior-ell` and watch the posterior (Step 2.4 caveat),
   and test a truth that is *not* a plausible draw from the prior.
4. **Amortisation gap**: CVAE vs HMC on the *same* learned decoder (currently they use different decoders).
5. **Interpretability (Step 6)**: traversals exist only for the plain VAE; MI (KSG) and the sensitivity
   `S_{i,D} = Σ_j |σ_j ∂μ_i/∂D_j|` are not yet implemented. In the toy the 40 observables map to x-regions, so
   the expected answer (each latent ↔ a band of x) is known — a good check before NNPDF.
6. **Scale-up path**: export FK tables + C from validphys for an NNPDF4.0-like runcard, build fake universes
   from replicas, and port `toy_common` to multi-flavour (see §6).
