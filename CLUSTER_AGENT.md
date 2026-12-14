# Brief for the Claude instance on the cluster: CVAE on the full NNPDF problem

You are taking over the step from a working toy to the real NNPDF problem. Read this file to the end before
doing anything. You work for the user (a PhD student in the NNPDF/Bayesian-PDF group). Their local Claude wrote
this brief and has never seen your cluster, so **verify every path, account and partition below before using it**.

## 1. Goal

Implement and validate a **conditional VAE** that maps the NNPDF4.0 data vector `D` (~4600 points) to samples of
the 8 fitted PDFs at Q0 = 1.65 GeV, in one forward pass. The model is trained on fake universes made with the
**real** FK tables and covariance. Then compare it with NNPDF4.0 on real data. The full plan, the design decisions
and the acceptance gates are in **`integrate.md`**. Follow its phases 0 → 4 in order. Phase 5 is out of scope
unless the user asks.

## 2. Read first, in this order

1. `integrate.md`: the plan you are executing (phases, gates, code layout, risks).
2. `WORKFLOW.md`: how NNPDF/n3fit, the toy (`../bayesian-pdf-toy`) and this project fit together, with file and
   function pointers into `../nnpdf`.
3. `02_VAE_on_toy_PDF.ipynb`, section 10: the CVAE you are scaling up. Note its decoder form
   `M0 + 0.3·M0·NN` and why β must end at 1.
4. `toy_common.py`, `cvae.py`: reference implementations (evaluation, W2, exact posterior, the CVAE class).
5. `PDFsgotLatent.pdf`: the scientific plan (Steps 2, 3, 5, 7).
6. In `../nnpdf` (branch `Bayesian_NNPDF`), read before writing extraction code:
   * `n3fit/src/n3fit/CLAUDE.md`;
   * `n3fit/src/n3fit/bnn_inference.py` (`_reconstruct_training_data`: data and covmats without fitting);
   * `validphys2/src/validphys/convolution.py`;
   * `n3fit/src/n3fit/layers/{DIS,DY,rotations}.py`;
   * `n3fit/src/n3fit/msr.py`;
   * `n3fit/src/n3fit/mc_dropout_assemble.py` (exportgrid writer pattern);
   * `job_scripts/post.sh`.

## 3. Environment: discover it, don't assume it

Two cluster set-ups appear in the user's scripts. Find out which one you are on (`hostname`, `echo $HOME`,
`sinfo -s`, `sacctmgr show assoc user=$USER format=account,partition,qos`):
* `../nnpdf/job_scripts/*.sh`: partition `general`, home `/home/dakshanshchawda/`, conda env `environment_nnpdf`
  (activated with `source ~/miniconda3/etc/profile.d/conda.sh`);
* `../nnpdf/slurm/*.slurm`: Leonardo/CINECA, account `inf26_pml4hep_0`, partitions `dcgp_usr_prod` (CPU) and
  `boost_usr_prod` (GPU). Note that `run_n3fit_array.slurm` uses **another user's** paths (`rbonnetg`):
  never write there.

Set up the environment as follows:
* Python env: **do not modify `environment_nnpdf`**. Clone it
  (`conda create -n nnpdf_cvae --clone environment_nnpdf`) and install a CUDA build of PyTorch that matches the
  node's driver into the clone. Check with `python -c "import validphys, n3fit, torch; print(torch.cuda.is_available())"`
  on a GPU node.
* Data: validphys downloads theory `40_000_000` and the PDF sets on first use (`vp-get theoryID 40_000_000`,
  `vp-get pdf 240701-02-rs-nnpdf40-baseline`, `vp-get fit …`). Check `nnprofile` for where they go; large files
  belong on scratch or work storage, not `$HOME`.
* If a step needs something you cannot find (account, storage path, a PDF set), **stop and ask the user**.
  Do not guess.

## 4. Repositories and git rules

* This repo: `https://github.com/Dakshansh-Chawda/PDFsgotLatent` (the user's own). Lay it out next to the nnpdf
  checkout as `<root>/PDFsgotLatent` and `<root>/nnpdf` (plus `<root>/bayesian-pdf-toy` if you run the toy
  scripts). The scripts import `../bayesian-pdf-toy` relatively. The toy lives at
  `github.com/ramonpeter/bayesian-pdf-toy`, a collaborator's repo: clone it read-only, and ask the user if you
  lack access. The nnpdf checkout must be on branch `Bayesian_NNPDF`.
* Work on a branch `nnpdf-cvae`. Commit small, logical steps. Push to this repo's `origin` only.
* `../nnpdf` has `origin = github.com/NNPDF/nnpdf`, the **collaboration's upstream**. **Never push, open PRs or
  create branches there.** Import from it; do not edit its source. If you believe an nnpdf change is unavoidable,
  stop and ask.
* Never commit large artefacts. Keep bundles, pools, checkpoints, fit folders and LHAPDF grids on scratch, add them
  to `.gitignore`, and record their paths in the phase reports. Commit code, configs, small plots (< 1 MB) and
  reports.
* Never commit credentials, tokens or `nnprofile` files containing personal paths.

## 5. Compute rules

* Short interactive tests (< 10 min, 1 GPU) on a debug/interactive partition are fine. Anything longer goes
  through `sbatch` with explicit `--time`, `--mem` and GPU count, with logs in `nnpdf_cvae/slurm/logs/`.
* **Ask the user before submitting** any single job over 8 GPU-hours, more than 10 jobs at once, or any n3fit
  replica fit (Phase 3's optional closure comparison).
* Make training resumable (checkpoint every N steps, `--resume`), so time limits are harmless.
* Seed everything and record config, git commit, env and node in every output folder (as `toy_common.outdir` does).

## 6. How to work through the phases

For each phase in `integrate.md` §6:
1. Implement it in `nnpdf_cvae/` (layout in `integrate.md` §7).
2. Run its gate checks.
3. Write `nnpdf_cvae/reports/phaseN.md` containing: what was done, the commands, the numbers against the gate
   targets, plots, where the artefacts are, and the verdict PASS or FAIL.
4. Commit and push the report and code.
5. If the gate **passes**, continue. If it **fails**, make at most two focused attempts (log what you changed and
   why). If it still fails, stop and report to the user with your diagnosis. Do not lower a gate threshold or
   change β, the prior or the cuts to make a gate pass.

Non-negotiables from the toy (`integrate.md` §1):
* β = 1 at the end of training;
* the decoder predicts `m + s·NN` with the pool mean and sd;
* σ_x is learned and never added to members;
* the same theory, cuts and covmat as the NNPDF4.0 baseline;
* overfitting is judged on held-out universes, not on a data split.

## 7. What to hand back

At the end, or when blocked, give a summary message with:
* the phase reached;
* a gate table (metric, target, value);
* the key plots: band vs NNPDF4.0 per flavour, coverage per region, SBC histograms, σ_x / sd_post;
* the open problems;
* the exact commands to reproduce.

Keep the claims to what was measured. If something was not run or not checked, say so.
