# integrate.md — applying the conditional VAE to the full NNPDF problem

*Plan, written 2026-12-14. Inputs:*
* *`02_VAE_on_toy_PDF.ipynb` §10, the step-by-step CVAE;*
* *`cvae.py` and `toy_common.py`;*
* *`WORKFLOW.md`, which explains the toy and the NNPDF machinery;*
* *a read-only survey of `../nnpdf`, branch `Bayesian_NNPDF`.*

*Steps 2, 3, 5 and 7 of `PDFsgotLatent.pdf` refer to that plan.*

---

## 0. Goal in one paragraph

We train one conditional VAE that, given the NNPDF4.0 data vector `D` (~4600 points), returns samples from
`p(f | D)` for the 8 fitted PDFs at `Q0 = 1.65 GeV`. It does this in **one forward pass**: there are no
replicas and no retraining. The model is trained on "fake universes", pairs `(f(k), D(k) = T[f(k)] + ε(k))`,
built with the **real** FK tables and covariance. It is then validated in two ways:
* by closure on held-out universes;
* on real data against NNPDF4.0, through the standard validphys tools (`evolven3fit`, `postfit`, `vp-comparefits`).

## 1. What the toy established (and what must carry over)

| lesson | evidence | consequence for NNPDF |
|---|---|---|
| The plain VAE of Eq. 4 (encoder sees `D`, loss vs truth) is **not calibrated**: the band width is set by σ_rec, not by the data. | `vae_pdf_toy.py` σ_rec scan: width 0.01–0.65 × exact, coverage 1–14 %. Notebook 02: width 0.08, coverage 0.03. | Use the **CVAE** objective only. |
| The CVAE maximises `E log p(f \| D)` over the joint, so its optimum *is* the posterior, width included. This holds only if **β = 1** at the end. | Notebook 02 §10.3 | β = 1 after warm-up. Never tune β for "nicer" bands. |
| The band is only as good as the decoder's **precision**. The learned residual σ_x must be below the posterior sd, otherwise the latents absorb the decoder error as extra spread. | `cvae.py` (decoder = preprocessing × NN, 8k steps): σ_x/sd_post = 2.46, width 1.64. Notebook (decoder = **M0 + S0·NN**, 12k steps): σ_x/sd_post = 0.68, width 1.18, coverage 0.63 vs 0.69 exact. | Decoder **must** predict the deviation from the prior mean in units of the prior sd. In NNPDF the posterior/prior width ratio is ~10× smaller than in the toy (~1–3 % vs ~10–30 %), so the precision requirement is ~10× harder. Budget a large decoder and long training. |
| Do not add σ_x to the members: it is independent at each x, so the curves come out jagged. | notebook 02 §10.7 | Members = decoder mean at sampled z. This is the same "coherent noise" lesson as n3fit's local-reparameterisation trick (`../bayesian-pdf-toy/docs/n3fit_correspondence.md`). |
| Data that sit at the exact centre of the training distribution are atypical inputs. | Notebook note on dataset 0 when prior mean = truth | Check where the real `D` falls within the prior predictive distribution (§6, Phase 4). |
| Linear-Gaussian set-up ⇒ exact posterior ⇒ W2 / width-ratio tests are possible. | `toy_common.Prior.posterior` | Keep an exact test in the real geometry: DIS-only data with a GP prior (Phase 2). |

## 2. Problem definition on the NNPDF side

* **Theory and data:** copy them from `../nnpdf/n3fit/runcards/examples/OTHERS/nnpdf40-like.yml`:
  * `dataset_inputs` and `theoryid: 40_000_000`;
  * `t0pdfset: 240701-02-rs-nnpdf40-baseline`;
  * cuts `q2min: 3.49`, `w2min: 12.5`;
  * the same positivity and integrability sets.

  Do not change cuts or theory: the comparison with NNPDF4.0 must be like-for-like.
* **The function to learn:** the 8 fitted evolution-basis PDFs `(Σ, g, V, V3, V8, T3, T8, T15=c⁺)` at Q0, as
  `xf`. They are mapped to the 14-entry FK basis with n3fit's fixed rotation (`n3fit/layers/rotations.py:FkRotation`).
  The photon is zero.
* **Forward model:** `T[f]`.
  * DIS points are linear: `einsum('nxf,bxf->bn')`, as in `n3fit/layers/DIS.py`.
  * Hadronic points are bilinear: `einsum` over (x1, f1, x2, f2) restricted to the active channels, as in `n3fit/layers/DY.py`.
  * The notes' `D = A f + ε` is therefore only *locally* linear. There is no closed-form posterior for the full data.
* **Covariance:** a single fixed `C` (≈ 4600 × 4600). Use exactly the matrix n3fit fits with: the t0 covariance from
  `validphys/n3fit_data.py:fitting_data_dict` (`bnn_inference.py:_reconstruct_training_data` rebuilds the whole
  dict without fitting). Include any theory covmat (nuclear/deuteron) that the runcard switches on. The same `C`
  generates the noise and whitens the encoder input.
  * *Simplification to note:* in reality the multiplicative uncertainties make `C` depend on the truth (t0 prescription).
    A later robustness check builds `C(k)` from each universe's own predictions.
* **No training/validation split of the data.** n3fit splits the data because it trains on one dataset. Here
  overfitting is controlled by **held-out universes**, so the encoder always sees all ~4600 points.

## 3. The prior: where the fake truths come from (the key scientific choice)

"The family of truths **is** the prior" (notes, Step 2.4). It sets the band wherever the data are weak (small x, large x,
strangeness, charm). Build it in layers and keep a width knob for the sensitivity test.

| pool | construction | use |
|---|---|---|
| **P0 replicas** | 1000 NNPDF4.0 replicas (or the baseline fit's replicas) at Q0, from LHAPDF via `validphys.gridvalues.grid_values`, rotated to the fitted basis | pipeline debugging only. It is circular (fitted to the same `D`) and far too narrow. |
| **P1 deformed replicas** (baseline) | `f_a(x) = f_rep,a(x) + λ · s_a(x) · g_a(x)`. `g_a` is a GP in ln x per flavour (ℓ ≈ 1–2), `s_a` is the NNPDF4.0 replica sd with a floor, and λ ≈ 3–5 ⇒ the prior is several × wider than NNPDF4.0. Then **impose the sum rules** with n3fit's normalisation convention (momentum → gluon normalisation; valence V, V3, V8 integrals). Then **reject** members with negative positivity observables (positivity FK tables). | main training prior. Vary λ to test prior sensitivity. |
| **P2 architecture prior** | untrained n3fit networks: random init and random preprocessing exponents in the runcard ranges, MSR applied. Build them through `n3fit.model_gen.generate_pdf_model` and evaluate on the grid. Same positivity filter. | the prior NNPDF uses implicitly; not centred on NNPDF4.0, so it removes the circularity. Final cross-check, or a mixture with P1. |

Representation: every truth lives on one **master x-grid**, the union of:
* the FK x-grid (as `ModelTrainer._xgrid_generation` builds it);
* a log grid down to 1e-6 for small-x extrapolation;
* the large-x points;
* the sum-rule integration grid.

Store per pool the mean `m_a(x)` and sd `s_a(x)` on that grid. They define the decoder's output scaling and the
input scaling of the recognition network. Interpolate in ln x where the decoder is queried off-grid (e.g. the
196-point export `XGRID` down to 1e-9).

Prior diagnostics before any training:
* sum-rule residuals below 1e-3;
* positivity pass rate;
* the prior band vs the NNPDF4.0 band per flavour;
* the **prior predictive** check: the whitened real data `C^{-1/2}(D − T[m])` must look like a typical draw of the
  whitened fake data. Compare the χ² distribution and the per-dataset pulls. If the real `D` is out of
  distribution, the encoder output on it means nothing.

## 4. Architecture (generalising notebook 02 §10 / `cvae.py`)

```
D (4600) ──whiten C^{-1/2}(D − T[m])──▶ embed E ──▶ e (128)
                                            │
          recognition q(z | f, e): (e, (f−m)/s on master grid, 8 fl) ──▶ μ_q, logσ²_q     [training only]
          prior       p(z | e)   : e ──▶ μ_p, logσ²_p
          decoder     f_a(x) = m_a(x) + s_a(x) · NN_a(z, e, x, ln x)   → 8 outputs per x, queried at any x
          residual    σ_x[a, x] = s_a(x) · exp(r[a, x])   (learned, NLL only, never added to members)
loss = Σ_{a,x∈master} GaussNLL(f_true; f_θ, σ_x²) + β(step) · KL(q ‖ p),   β → 1
```

* **Embedding E.**
  * Baseline: an MLP 4600 → 1024 → 512 → 128 with LayerNorm and SiLU.
  * Option A (recommended experiment): an x-space input `b = Jᵀ C⁻¹ (D − T[m])`, where `J = ∂T/∂f` at the prior
    mean. For DIS this is `Aᵀ C⁻¹ r`, a sufficient statistic of the linear problem. It lives on the 8 × n_x
    decoder grid, about 400 numbers instead of 4600.
  * Option B (needed for Step 6.3 and for robustness to missing datasets): per-dataset sub-encoders, summed
    (DeepSets-style).
* **Latent dimension:** scan d_z ∈ {16, 32, 64}.
  * Starting point: the NNPDF4.0 Hessian set has 50 eigenvectors.
  * Read the per-latent KL to see how many are used (notebook §10.9 item 5).
  * The decoder also sees `e`, so `z` only has to carry what the data leave open.
* **Sum rules in the decoder** (Phase 3+): a differentiable normalisation layer, as in `n3fit/msr.py`, applied to
  the decoder output on the integration grid. Since every truth satisfies the sum rules, start without it and
  measure the violations. Add the layer if they exceed ~1e-3.
* **Precision:** float32 for training. Check the final σ_x/sd_post in float64 evaluation.
* **Training:** Adam, cosine LR, linear KL warm-up to β = 1 over the first ~10 % of steps, batch 512–2048 universes.
  * Generate fresh universes every step **on the GPU**: GP deformations on the master grid → sum rules →
    positivity filter → `T[f]` → `+ L_C ε`.
  * If generation is the bottleneck, pre-compute a pool of 10⁵–10⁶ noiseless `(f, T[f])` pairs once and draw
    fresh noise every step. Noise is cheap; truths are reused.
  * Expect ~10⁵–10⁶ steps. Stop on the held-out closure metrics (§5), not on the loss.

## 5. Validation metrics (same names as the toy, so tables line up)

On ≥ 500 **held-out universes** (closure), per flavour and per x-region (data / small-x / large-x):
* 1σ and 2σ coverage of the truth (targets 0.68 / 0.95);
* `R_bv = √(⟨B⟩/⟨V⟩)` and `ξ` in data space, with `toypdf/metrics.py` definitions and the real `C`
  (target R_bv ≈ 1, ξ ≈ 0.68);
* **SBC rank histograms** for scalar summaries (e.g. g(0.01), Σ(0.1), V(0.3), the momentum fractions, a few
  luminosities at 125 GeV): they should be uniform;
* σ_x / posterior sd and the per-latent KL (decoder precision and latent usage).

Exact test (Phase 2 only): the W2² mean and covariance parts against the closed-form posterior, and the median
`sd_cvae / sd_exact` in the data region (target 0.9–1.1).

On **real data**, after exporting to an LHAPDF set (§6, Phase 4):
* `vp-comparefits` against `240701-02-rs-nnpdf40-baseline`;
* total and per-dataset χ²/N of the decoded members;
* φ, the distances, band ratios per flavour, luminosities;
* positivity (`validphys/replica_checks.py`) and integrability.

## 6. Phases, deliverables and gates

Each phase ends with a short report `nnpdf_cvae/reports/phaseN.md` (numbers, plots, verdict). Do not start a
phase until the previous gate passes.

**Phase 0 — extract the problem bundle.**
* Write `nnpdf_cvae/extract.py`, which uses validphys to save:
  * the real `D` and `C`, plus `L_C`;
  * the dense FK tensors (DIS, and hadronic restricted to active channels);
  * the FK x-grids, the master grid and the rotation matrices;
  * the positivity and integrability FK tables;
  * dataset boundaries and metadata.
* Write `forward.py`: a torch `T[f]` for a batch of `f` on the master grid.
* Gate:
  * torch `T[NNPDF4.0 central]` matches `validphys.convolution.central_predictions` to < 1e-4 relative, point by point;
  * χ² of the baseline central matches validphys to < 1e-3;
  * the memory and time of one batched forward call are logged.

**Phase 1 — priors.** Implement pools P0 and P1 (and P2 if time allows) in `prior.py`.
* Gate: the §3 diagnostics pass; the prior band is ≥ 3× the NNPDF4.0 band in the data region; the real data are
  typical under the prior predictive.

**Phase 2 — DIS-only exact test (the toy in the real geometry).**
* Take a **Gaussian** prior: a GP per flavour around the NNPDF4.0 mean, with no positivity cut, so the problem
  stays linear-Gaussian.
* Restrict to the DIS datasets. The posterior is then exact: port `toy_common.Prior.posterior` with
  `H = [A_DIS rotated to the fitted basis]`.
* Train the CVAE.
* Gate: width ratio 0.9–1.15 in the data region; coverage within ±0.03 of the exact posterior; W2² mean part
  ≪ prior→posterior. This is where the decoder-precision problem must be solved.

**Phase 3 — full data, prior P1, closure.**
* Train on all datasets and run the §5 closure metrics.
* Gate: coverage 0.63–0.73 in the data region for each flavour; SBC histograms uniform; R_bv in 0.85–1.15.
* Optional like-for-like comparison: on 2–3 held-out universes, also run a standard n3fit closure test
  (export the truth as an LHAPDF set, `fakedata: true`, 100 replicas). Compare the CVAE band with the MC-replica band
  on the *same* L1 data.

**Phase 4 — real data.**
* Run `D_real → 1000 members` on the 196-point export `XGRID`.
* Rotate fitted → 14 evolution → LHA with n3fit's `evln2lha`.
* Write `replica_N/*.exportgrid` (reuse the writer pattern of `../nnpdf/n3fit/src/n3fit/mc_dropout_assemble.py`).
* Run `evolven3fit`, `postfit` and `vp-comparefits` (the commands are in `../nnpdf/job_scripts/post.sh`).
* Report χ², the band comparison, positivity/integrability, and the λ sensitivity (P1 with λ = 3 vs 5) and P1 vs P2.

**Phase 5 — outlook (not in the first round).**
* Latent HMC with an unconditional decoder (Step 7; `latent_mcmc.py` ported) to measure the amortisation gap.
* Interpretability: latent traversals per flavour, mutual information with the KSG estimator, and the sensitivity
  `S_{i,D} = Σ_j |σ_j ∂μ_p,i/∂D_j|` per dataset via autograd (Step 6).
* VAE vs GAN through `../nnpdf/pycompressor` (Step 4).

## 7. Code layout (new, inside this repo)

```
PDFsgotLatent/nnpdf_cvae/
  config/          yaml runcards for the cvae (datasets/theory copied from nnpdf40-like.yml, prior, model, training)
  extract.py       validphys → bundle (npz/h5 + json metadata)        [needs the nnpdf env]
  forward.py       torch T[f], DIS + hadronic, batched, GPU
  prior.py         pools P0/P1/P2, sum rules, positivity filter, (m, s) per flavour
  model.py         embed / recognition / prior / decoder / residual (generalises toy_common + cvae.py)
  train.py         training loop, checkpoints, resumable
  evaluate.py      closure metrics, SBC, exact DIS test, plots
  export.py        members → exportgrids fit folder → (evolven3fit, postfit via shell)
  slurm/           job scripts
  reports/         phaseN.md (small, committed)
```

Big artefacts (bundles, checkpoints, pools, fit folders) stay on the cluster scratch disk and are **not committed**
(`.gitignore`). The `../nnpdf` source is **imported, not modified**.

## 8. Risks and open questions

1. **Decoder precision** (the main technical risk). If σ_x cannot reach below the posterior sd, try:
   wider/deeper decoder; Fourier features of ln x; more steps; the x-space input of §4; a separate small residual
   head per flavour; float64 fine-tuning.
2. **Prior dominance at the edges.** At small x, large x, strangeness and charm the answer is the prior. Always
   report λ and P1 vs P2 side by side.
3. **Circularity.** P0/P1 are centred on a fit to the same data. P1 is acceptable only with a large λ; P2 is the
   honest check.
4. **Non-linearity.** Hadronic data make `Σ_post` depend on `D` and possibly non-Gaussian. A diagonal-Gaussian
   `p(z|D)` with a nonlinear decoder can represent this, but check the SBC histograms for skew.
5. **`C` fixed vs truth-dependent** (t0, multiplicative uncertainties): do a robustness run with `C(k)`.
6. **Out-of-distribution real data** (dataset tensions): prior predictive check (Phase 1); compare `e(D_real)` with
   the embedding cloud of the universes.
7. **Positivity and sum rules on decoded members:** measure, then build them in if needed (notes: "physics-informed
   decoder").
