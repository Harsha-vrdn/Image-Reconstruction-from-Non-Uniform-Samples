# Image Reconstruction from Non-Uniform Samples with a DCT–ℓp Prior

Reconstructing a full image from a small random subset of its (noisy) pixels by exploiting sparsity in the DCT domain. The problem is posed as

$$\min_x \; J(x) = \lVert Wx - m \rVert_2^2 + \lambda \sum_{i=1}^{N} \left(\varepsilon + y_i^2\right)^{p}, \qquad y = \mathrm{DCT}(x)$$

where $W$ keeps only the sampled pixels, $m$ holds the noisy measurements, and $0 < p < 1$ makes the prior nonconvex (stronger sparsity than ℓ1).

The non-convex penalty is handled with **Majorization–Minimization (MM)**: each step replaces the penalty with a weighted quadratic (or weighted ℓ1) upper bound that is easy to minimise. Two inner solvers are implemented:

| Script | Method | What it does |
|---|---|---|
| [`src/mm_cg.py`](src/mm_cg.py) | **MM–CG** | Each MM step solves a matrix-free linear system $(M + \lambda\,\mathrm{IDCT}\,\mathrm{diag}(w)\,\mathrm{DCT})\,x = W^\top m$ with Conjugate Gradient. Sweeps sampling ratios r ∈ {0.1, 0.2, 0.3, 0.5}, p ∈ {0.3, 0.4, 0.5} and λ ∈ {1e-4 … 1} on *Cameraman* and *Lena* with 30 dB SNR noise. |
| [`src/mm_admm.py`](src/mm_admm.py) | **MM–ADMM** | Each MM step solves a reweighted-ℓ1 problem with ADMM (closed-form pixel update + soft-thresholding in the DCT domain). Grid sweep over p and λ on *Lena* at 25 % sampling. |

The full derivation, experimental setup and discussion are in the [project report](report/LNO_Report.pdf).

## Results

### MM–CG — best PSNR (dB) over the (p, λ) grid

| Image | r = 0.1 | r = 0.2 | r = 0.3 | r = 0.5 |
|---|---|---|---|---|
| Cameraman | 18.75 | 20.68 | 21.99 | 24.93 |
| Lena | 20.19 | 21.99 | 23.42 | 25.88 |

| Sampled + noisy (r = 0.3) | MM–CG reconstruction |
|---|---|
| ![](results/mm_cg/lena_r30_noisy.png) | ![](results/mm_cg/lena_r30_recon_p0.5_lam0.01.png) |
| ![](results/mm_cg/cameraman_r30_noisy.png) | ![](results/mm_cg/cameraman_r30_recon_p0.5_lam0.01.png) |

PSNR vs λ and convergence curves for every setting are in [`results/mm_cg/`](results/mm_cg/).

### MM–ADMM — Lena, 25 % sampling

Best PSNR **21.95 dB** at p = 0.5, λ = 1e-2. Full grid in [`results/mm_admm/results_array.csv`](results/mm_admm/results_array.csv).

![](results/mm_admm/comparison_p0.5_lambda1e-02.png)

### Takeaways
- PSNR rises steadily with the sampling ratio; even at 10 % of pixels the images remain clearly recognisable.
- λ has a clear sweet spot: too small leaves noise and artifacts, too large over-smooths.
- Smaller p promotes sparser DCT coefficients but makes the problem harder and more sensitive to λ.
- The MM objective decreases monotonically, and warm-starting CG with the previous iterate keeps each step cheap.

## Repository layout

```
├── src/
│   ├── mm_cg.py          # MM–CG solver + experiment sweep
│   └── mm_admm.py        # MM–ADMM solver + grid sweep
├── data/                 # test images (cameraman.tif, lena.png)
├── results/
│   ├── mm_cg/            # masks, noisy inputs, reconstructions, PSNR-vs-λ, convergence plots
│   └── mm_admm/          # reconstructions, comparisons, per-run histories, results table
├── report/LNO_Report.pdf # full write-up
└── requirements.txt
```

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/mm_cg.py      # writes to results/mm_cg/
python src/mm_admm.py    # writes to results/mm_admm/
```

The MM–CG sweep runs 2 images × 4 ratios × 15 (p, λ) pairs, so expect it to take a while.

## Author

M. Harsha Vardhan — M.Tech in Signal Processing
