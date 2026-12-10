#!/usr/bin/env python3
"""
MM-ADMM (DCT - l_p prior) reconstruction grid sweep
Dependencies: numpy, scipy, Pillow (PIL), matplotlib
Saves:
 - reconstruction images
 - comparison images
 - history logs
 - results_array.npy and results_array.txt and results_array.csv

Run from anywhere:  python src/mm_admm.py
Outputs go to results/mm_admm/.
"""

import os
import time
import math
import csv
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.fftpack import dctn, idctn

# ----------------------------
# Utility functions
# ----------------------------
def dct2(x):
    """2D orthonormal DCT (type-II)"""
    return dctn(x, type=2, norm='ortho')

def idct2(x):
    """2D orthonormal inverse DCT (type-II used as idct with ortho)"""
    return idctn(x, type=2, norm='ortho')

def soft_threshold(z, thresh):
    return np.sign(z) * np.maximum(np.abs(z) - thresh, 0.0)

def psnr(target, ref, data_range=1.0):
    """Peak Signal-to-Noise Ratio for images in [0,1]"""
    mse = np.mean((target - ref) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10((data_range ** 2) / mse)

# ----------------------------
# Settings (user-specified)
# ----------------------------
eps = 1e-6                       # ε
p_list = [0.3, 0.4, 0.5]         # p choices
lambda_list = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # λ choices
MM_tol = 1e-4                    # MM stopping tolerance (relative change)
CG_tol = 1e-6                    # CG tolerance (not used here but saved for completeness)

# ADMM inner solver settings
rho = 1.0
max_outer = 100
max_inner = 600
tol_primal = 1e-4
tol_dual = 1e-4

# Output directory
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "results", "mm_admm")
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------
# Load or create image
# ----------------------------
def load_or_create_image(size=256):
    input_candidates = [os.path.join(DATA_DIR, "lena.png"), os.path.join(DATA_DIR, "cameraman.tif")]
    for p in input_candidates:
        if os.path.exists(p):
            try:
                img = Image.open(p).convert("L")
                img = img.resize((size, size))
                arr = np.array(img).astype(np.float32) / 255.0
                print("Loaded input image from:", p)
                return arr
            except Exception as e:
                print("Failed to load", p, ":", e)
    # create synthetic test image if no input
    N = size
    xv, yv = np.meshgrid(np.linspace(-1,1,N), np.linspace(-1,1,N))
    r = np.sqrt(xv**2 + yv**2)
    pattern = 0.5*(1 + np.sin(10 * r * math.pi)) * np.exp(-3*r)
    gradient = np.linspace(0, 1, N)[None, :]
    synth = (0.6*pattern + 0.4*gradient).astype(np.float32)
    synth = (synth - synth.min())/(synth.max()-synth.min())
    print("No input image found — synthetic test image generated.")
    return synth

orig = load_or_create_image(256)

# ----------------------------
# Measurement mask and observed data
# (fixed random seed for reproducibility)
# ----------------------------
np.random.seed(0)
mask_rate = 0.25
mask = (np.random.rand(*orig.shape) < mask_rate).astype(np.float32)
m = mask * orig  # observed (zero-filled where missing)

# Save original / observed / mask
Image.fromarray(np.uint8(orig*255)).save(os.path.join(OUT_DIR, "original.png"))
Image.fromarray(np.uint8(m*255)).save(os.path.join(OUT_DIR, "observed.png"))
Image.fromarray((mask*255).astype(np.uint8)).save(os.path.join(OUT_DIR, "mask.png"))

# ----------------------------
# Solver functions
# ----------------------------
def x_update(st, m, M, rho):
    """Closed-form x update using diagonal of measurement operator"""
    # st is idct(v - u) (image domain)
    return np.where(M==1, (m + rho*st) / (1.0 + rho), st)

def run_admm(x0, v0, u0, w, m, M, rho, lambda_reg, max_iter=500, tol_p=1e-4, tol_d=1e-4):
    """Runs ADMM inner loop to (approx) minimize with fixed weights w"""
    x = x0.copy()
    v = v0.copy()
    u = u0.copy()
    n_pixels = x.size
    for it in range(max_iter):
        st = idct2(v - u)                  # intermediate image
        x_prev = x.copy()
        # x-update
        x = x_update(st, m, M, rho)
        # v-update (shrinkage in transform domain)
        z = dct2(x) + u
        v_prev = v.copy()
        thresh = (lambda_reg / rho) * w
        v = soft_threshold(z, thresh)
        # dual update
        u = u + dct2(x) - v
        # residual checks
        r = dct2(x) - v
        s = rho * idct2(v - v_prev)
        norm_r = np.linalg.norm(r.ravel())
        norm_s = np.linalg.norm(s.ravel())
        if (norm_r <= tol_p) and (norm_s <= tol_d):
            break
    return x, v, u, it+1, norm_r, norm_s

# ----------------------------
# Main grid sweep
# ----------------------------
results_array = []   # list of dicts recording outputs for each (p, lambda)
summary_list = []

start_all = time.time()
for p_val in p_list:
    for lam in lambda_list:
        run_start = time.time()
        # initialization
        x_k = m.copy()                    # zero-filled init
        yhat_k = dct2(x_k)                # initial transform coef
        w = p_val * (eps + np.abs(yhat_k))**(p_val - 1)  # initial weight
        history = []

        for k in range(max_outer):
            x0 = x_k.copy()
            v0 = yhat_k.copy()
            u0 = np.zeros_like(v0)
            x_final, v_final, u_final, its, nr, ns = run_admm(
                x0, v0, u0, w, m, mask, rho, lam, max_inner, tol_primal, tol_dual
            )
            # update weights (MM)
            yhat_new = v_final.copy()
            w_new = p_val * (eps + np.abs(yhat_new))**(p_val - 1)
            rel_change = np.linalg.norm(x_final - x_k) / max(1.0, np.linalg.norm(x_k))
            history.append({'outer': k, 'inner_iters': its, 'rel_change': float(rel_change),
                            'primal_res': float(nr), 'dual_res': float(ns)})
            x_k = x_final.copy()
            yhat_k = yhat_new.copy()
            w = w_new.copy()
            if rel_change <= MM_tol:
                break

        reconstructed = np.clip(x_k, 0.0, 1.0)
        # File names
        fname = f"recon_p{p_val:.1f}_lambda{lam:.0e}.png"
        comp_name = f"comparison_p{p_val:.1f}_lambda{lam:.0e}.png"
        logname = f"history_p{p_val:.1f}_lambda{lam:.0e}.txt"

        # Save images and log
        Image.fromarray(np.uint8(reconstructed*255)).save(os.path.join(OUT_DIR, fname))

        # Save comparison figure (original | observed | reconstructed)
        fig, axes = plt.subplots(1,3, figsize=(9,3))
        axes[0].imshow(orig, cmap='gray'); axes[0].set_title('Original'); axes[0].axis('off')
        axes[1].imshow(m, cmap='gray'); axes[1].set_title('Observed'); axes[1].axis('off')
        axes[2].imshow(reconstructed, cmap='gray'); axes[2].set_title(f'Recon p={p_val}, λ={lam}'); axes[2].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, comp_name), bbox_inches='tight', dpi=150)
        plt.close(fig)

        # Save history log
        with open(os.path.join(OUT_DIR, logname), "w") as f:
            for h in history:
                f.write(str(h) + "\n")

        # compute PSNR against original (if you want metrics)
        try:
            my_psnr = psnr(reconstructed, orig, data_range=1.0)
        except Exception:
            my_psnr = None

        # Record in results_array
        rec_path = os.path.relpath(os.path.join(OUT_DIR, fname), ROOT)
        comp_path = os.path.relpath(os.path.join(OUT_DIR, comp_name), ROOT)
        hist_path = os.path.relpath(os.path.join(OUT_DIR, logname), ROOT)
        entry = {
            "p": float(p_val),
            "lambda": float(lam),
            "reconstruction": rec_path,
            "comparison": comp_path,
            "history": hist_path,
            "outer_iters": len(history),
            "final_rel_change": float(history[-1]['rel_change']) if history else None,
            "psnr": float(my_psnr) if my_psnr is not None else None
        }
        results_array.append(entry)
        summary_list.append(entry)

        run_elapsed = time.time() - run_start
        print(f"Done p={p_val}, λ={lam} — time {run_elapsed:.1f}s, outer iters {len(history)}, PSNR={my_psnr:.2f}")

end_all = time.time()
print("All done. Total time: {:.1f}s".format(end_all - start_all))

# ----------------------------
# Save results_array to disk (.npy, .txt and .csv)
# ----------------------------
import json
np.save(os.path.join(OUT_DIR, "results_array.npy"), results_array)  # can be loaded with np.load(..., allow_pickle=True)

with open(os.path.join(OUT_DIR, "results_array.txt"), "w") as f:
    for item in results_array:
        f.write(json.dumps(item) + "\n")

# CSV
csv_fields = ["p", "lambda", "reconstruction", "comparison", "history", "outer_iters", "final_rel_change", "psnr"]
with open(os.path.join(OUT_DIR, "results_array.csv"), "w", newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=csv_fields)
    writer.writeheader()
    for item in results_array:
        # make sure values are serializable/simple
        writer.writerow({
            "p": item["p"],
            "lambda": item["lambda"],
            "reconstruction": item["reconstruction"],
            "comparison": item["comparison"],
            "history": item["history"],
            "outer_iters": item["outer_iters"],
            "final_rel_change": item["final_rel_change"],
            "psnr": item["psnr"]
        })

print("Saved results array and CSV to:", OUT_DIR)
print("Example files:", os.listdir(OUT_DIR)[:12])
