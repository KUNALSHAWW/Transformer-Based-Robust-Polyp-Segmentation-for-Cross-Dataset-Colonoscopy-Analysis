"""Diagnostics pack: WHY does a Kvasir-trained model fail elsewhere?  CPU only, low memory, exposed sets only.

Uses the saved binary prediction masks of a results bundle (eval/A/<variant>/seed<s>/preds/<set>/<name>.png) and the ground truth
of Protocol A. Sets: Kvasir120, ClinicDB612, ColonDB, ETIS (CVC-300 is excluded: it duplicates ColonDB pictures). PolypGen is NOT used.
Every conclusion drawn from this script is observational (matched comparisons), not causal.

python analysis_diagnostics.py --data_root <prepared> --bundle <bundle folder> --out <folder> [--variant base] [--seeds 0 1 2] [--limit 0]
Outputs: diag_per_image.csv, diag_*.png, diag_key_numbers.md
"""
import argparse, os, sys, math
import numpy as np, pandas as pd, cv2
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splits import get_protocol

SETS = ["Kvasir120", "ClinicDB612", "ColonDB", "ETIS"]
BINS = [(0, .01, "<1%"), (.01, .03, "1-3%"), (.03, .06, "3-6%"), (.06, .12, "6-12%"), (.12, 2, ">=12%")]
RADII = [-4, -3, -2, -1, 0, 1, 2, 3, 4]          # GT dilation (+) / erosion (-) in pixels at a 543-px diagonal (the 384x384 diagonal)
KN = []


def kn(s=""):
    KN.append(s)


def binlab(a):
    return next(n for lo, hi, n in BINS if lo <= a < hi)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def morph(gt, r_px):
    if r_px == 0:
        return gt
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r_px) + 1, 2 * abs(r_px) + 1))
    return cv2.dilate(gt.astype(np.uint8), k).astype(bool) if r_px > 0 else cv2.erode(gt.astype(np.uint8), k).astype(bool)


def lesion_stats(pred, gt):
    """connected-component lesion statistics of one prediction"""
    lab, n = ndimage.label(pred, structure=np.ones((3, 3), int))      # 8-connected, as in metrics.n_components
    inter = (pred & gt)
    hit = np.unique(lab[inter]) if inter.any() else np.array([], int)
    fp = n - len(hit[hit > 0])
    union = (pred | gt).sum()
    return dict(n_pred=n, any_overlap=float(inter.any()), iou=float(inter.sum() / union) if union else 1.0, fp_comp=float(fp), empty=float(not pred.any()))


def image_features(img, gt):
    """picture and lesion descriptors at max side 384 (cheap)"""
    f = 384.0 / max(img.shape[:2])
    if f < 1:
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); gt = cv2.resize(gt.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    H, W = gt.shape
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV); lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    ring_w = max(2, int(round(0.04 * max(H, W))))
    outer = np.zeros((H, W), bool); outer[:ring_w] = outer[-ring_w:] = True; outer[:, :ring_w] = outer[:, -ring_w:] = True
    dark = img.max(2) < 20
    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    ps = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    yy, xx = np.mgrid[:128, :128]; rr = np.hypot(yy - 64, xx - 64)
    hf = float(ps[rr > 32].sum() / max(ps.sum(), 1e-9))
    out = dict(black_frac=float(dark.mean()), black_border_frac=float(dark[outer].mean()), sat_frac=float(((hsv[..., 2] > 245) & (hsv[..., 1] < 30)).mean()),
               L=float(lab[..., 0].mean()), a=float(lab[..., 1].mean()), b=float(lab[..., 2].mean()), Lstd=float(lab[..., 0].std()), hf_ratio=hf)
    if gt.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(3, int(0.04 * max(H, W))) + 1,) * 2)
        ring = cv2.dilate(gt.astype(np.uint8), k).astype(bool) & ~gt
        out["lesion_dE"] = float(np.linalg.norm(lab[gt].mean(0) - lab[ring].mean(0))) if ring.any() else float("nan")
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
        mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        edge = gt & ~cv2.erode(gt.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out["edge_grad"] = float(mag[edge].mean()) if edge.any() else float("nan")
        cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = sum(cv2.arcLength(c, True) for c in cnts); out["compactness"] = float(per ** 2 / (4 * math.pi * gt.sum()))   # 1 = circle, larger = rougher / elongated
        out["gt_comp"] = float(len(cnts))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data_root", required=True); ap.add_argument("--bundle", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="base"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tests = get_protocol(a.data_root, "A")[1]
    rows = []
    for s_name in SETS:
        items = tests[s_name][:a.limit] if a.limit else tests[s_name]
        for it in items:
            img = cv2.cvtColor(cv2.imread(it["img"]), cv2.COLOR_BGR2RGB); gt = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127
            r = dict(dataset=s_name, image=it["name"], H=gt.shape[0], W=gt.shape[1], area=float(gt.mean())); r["bin"] = binlab(r["area"])
            r.update(image_features(img, gt))
            diag = math.hypot(*gt.shape) / 543.06; preds = []
            for sd in a.seeds:
                p = cv2.imread(os.path.join(a.bundle, "eval", "A", a.variant, f"seed{sd}", "preds", s_name, it["name"] + ".png"), cv2.IMREAD_GRAYSCALE)
                if p is None: continue
                p = p > 127; preds.append(p)
                ls = lesion_stats(p, gt); r[f"dice_s{sd}"] = dice(p, gt); r.update({f"{k}_s{sd}": v for k, v in ls.items()})
                if sd == a.seeds[0]:
                    for rad in RADII: r[f"dice_gt{rad:+d}"] = dice(p, morph(gt, int(round(rad * diag))))
            if len(preds) >= 2:
                r["seed_disagree"] = float(1 - np.mean([dice(preds[i], preds[j]) for i in range(len(preds)) for j in range(i + 1, len(preds))]))
            rows.append(r)
        print(s_name, len(items), "done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(a.out, "diag_per_image.csv"), index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sc = a.seeds[0]; d["dice"] = d[f"dice_s{sc}"]; col = dict(zip(SETS, ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]))
    kn(f"# Diagnostics pack ({a.variant}, Protocol A, seeds {a.seeds}; exposed sets only; binary saved masks; observational)")
    kn(f"n pictures: " + ", ".join(f"{s} {int((d.dataset == s).sum())}" for s in SETS))
    # 1 size-Dice curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3)); edges = np.linspace(-3.3, 0, 12); mid = (edges[:-1] + edges[1:]) / 2
    kn(); kn("## D1. Dice by continuous lesion area (median Dice per log-area bin, bins with >=8 pictures)"); kn("| set | " + " | ".join(f"{10 ** m * 100:.2f}%" for m in mid) + " |"); kn("|---|" + "---|" * len(mid))
    for s_ in SETS:
        x = d[d.dataset == s_]; la = np.log10(np.clip(x.area.values, 5e-4, 1)); b = np.digitize(la, edges) - 1
        v = [np.median(x.dice.values[b == i]) if (b == i).sum() >= 8 else np.nan for i in range(len(mid))]; ax[0].plot(10 ** mid * 100, v, "o-", color=col[s_], label=s_)
        kn(f"| {s_} | " + " | ".join("-" if np.isnan(t) else f"{t:.2f}" for t in v) + " |")
    ax[0].set_xscale("log"); ax[0].set_xlabel("lesion area, % of picture"); ax[0].set_ylabel("median Dice"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[0].set_title("D1 size-Dice curves", fontsize=10)
    # 2 detection vs boundary
    names = [b[2] for b in BINS]; kn(); kn("## D2. Detection versus boundary (share of pictures, %): nothing | wrong place | detected, Dice<0.5 | 0.5-0.8 | >=0.8")
    kn("| set | size | n | nothing | wrong place | <0.5 | .5-.8 | >=.8 | median HD95 px of detected |"); kn("|---|---|---|---|---|---|---|---|---|")
    for s_ in SETS:
        for nm in names:
            x = d[(d.dataset == s_) & (d.bin == nm)]
            if len(x) < 5: continue
            e = x[f"empty_s{sc}"] == 1; w = (~e) & (x[f"any_overlap_s{sc}"] == 0); det = x[(~e) & (~w)]
            kn(f"| {s_} | {nm} | {len(x)} | {100 * e.mean():.0f} | {100 * w.mean():.0f} | {100 * ((det.dice < .5).sum()) / len(x):.0f} | {100 * (((det.dice >= .5) & (det.dice < .8)).sum()) / len(x):.0f} | {100 * ((det.dice >= .8).sum()) / len(x):.0f} | - |")
    # 3 lesion level
    kn(); kn("## D3. IMAGE-LEVEL localisation view (NOT lesion-level matching; mean over seeds): any pixel overlap with the whole GT, whole-mask IoU>=0.5, false-positive components (no GT overlap) per picture, pictures with any false component %")
    kn("| set | size | n | recall(any) | recall(IoU>=.5) | FP comp / picture | % pictures with FP comp |"); kn("|---|---|---|---|---|---|---|")
    sd_cols = [str(sd) for sd in a.seeds if f"dice_s{sd}" in d]
    for s_ in SETS:
        for nm in names + ["all"]:
            x = d[(d.dataset == s_) & ((d.bin == nm) | (nm == "all"))]
            if len(x) < 5: continue
            ra = np.mean([x[f"any_overlap_s{k}"].mean() for k in sd_cols]); ri = np.mean([(x[f"iou_s{k}"] >= .5).mean() for k in sd_cols]); fp = np.mean([x[f"fp_comp_s{k}"].mean() for k in sd_cols]); fpa = np.mean([(x[f"fp_comp_s{k}"] > 0).mean() for k in sd_cols])
            kn(f"| {s_} | {nm} | {len(x)} | {ra:.2f} | {ri:.2f} | {fp:.2f} | {100 * fpa:.0f} |")
    # 4 mask-style sweeps
    kn(); kn("## D4. Does a fixed GT dilation (+) or erosion (-) of the reference mask change Dice? (large lesions >=6%, seed " + str(sc) + "; radius in px at a 543-px diagonal)"); kn("| set | " + " | ".join(f"{r:+d}" for r in RADII) + " | best radius |"); kn("|---|" + "---|" * (len(RADII) + 1))
    for s_ in SETS:
        x = d[(d.dataset == s_) & (d.area >= .06)]
        if len(x) < 8: continue
        v = [x[f"dice_gt{r:+d}"].mean() for r in RADII]; ax[1].plot(RADII, v, "o-", color=col[s_], label=s_); kn(f"| {s_} | " + " | ".join(f"{t:.3f}" for t in v) + f" | {RADII[int(np.argmax(v))]:+d} |")
    ax[1].set_xlabel("GT dilation (+) / erosion (-), px"); ax[1].set_ylabel("mean Dice, lesions >=6%"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8); ax[1].set_title("D4 annotation-convention sweep", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "diag_d1_d4_size_and_style.png"), dpi=150); plt.close()
    # 5 fingerprints
    cols = ["black_frac", "black_border_frac", "sat_frac", "L", "b", "hf_ratio", "lesion_dE", "edge_grad", "compactness"]
    kn(); kn("## D5. Picture and lesion fingerprints (median [IQR] per set)"); kn("| feature | " + " | ".join(SETS) + " |"); kn("|---|" + "---|" * len(SETS))
    fig, ax = plt.subplots(3, 3, figsize=(13, 9))
    for k, c in enumerate(cols):
        kn(f"| {c} | " + " | ".join(f"{d[d.dataset == s_][c].median():.3f} [{d[d.dataset == s_][c].quantile(.25):.3f},{d[d.dataset == s_][c].quantile(.75):.3f}]" for s_ in SETS) + " |")
        ax.flat[k].boxplot([d[d.dataset == s_][c].dropna().values for s_ in SETS], showfliers=False); ax.flat[k].set_xticklabels([s_[:6] for s_ in SETS], fontsize=7); ax.flat[k].set_title(c, fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "diag_d5_fingerprints.png"), dpi=130); plt.close()
    # 6 dataset effect after size adjustment (hinge basis in log10 area, OLS; ClinicDB resampled by sequence)
    seq = pd.read_csv(os.path.join(a.data_root, "splits", "clinicdb_sequences.csv")).set_index("frame").sequence
    d["cluster"] = [f"C{seq[int(n)]}" if s_ == "ClinicDB612" else f"{s_}-{n}" for s_, n in zip(d.dataset, d.image)]
    la = np.log10(np.clip(d.area.values, 5e-4, 1)); knots = np.log10([.01, .03, .06, .12])
    X = np.column_stack([np.ones(len(d)), la] + [np.maximum(la - k, 0) for k in knots] + [(d.dataset == s_).values.astype(float) for s_ in SETS[1:]])
    def fit(idx): return np.linalg.lstsq(X[idx], d.dice.values[idx], rcond=None)[0][-3:]
    base_coef = fit(np.arange(len(d))); rng = np.random.default_rng(0); cl = d.cluster.values; ucl = np.unique(cl); idx_of = {c: np.where(cl == c)[0] for c in ucl}; bs = []
    for _ in range(400):
        pick = rng.choice(ucl, len(ucl)); bs.append(fit(np.concatenate([idx_of[c] for c in pick])))
    bs = np.array(bs); kn(); kn("## D6. Mean Dice difference to Kvasir120 AFTER adjusting for lesion area (piecewise-linear in log area; picture-level, ClinicDB resampled by sequence; 400 bootstrap)")
    kn("| set | adjusted difference [95% CI] | raw difference |"); kn("|---|---|---|")
    for j, s_ in enumerate(SETS[1:]):
        kn(f"| {s_} | {base_coef[j]:+.3f} [{np.percentile(bs[:, j], 2.5):+.3f},{np.percentile(bs[:, j], 97.5):+.3f}] | {d[d.dataset == s_].dice.mean() - d[d.dataset == 'Kvasir120'].dice.mean():+.3f} |")
    # 7 zoom_black gain vs black border
    pz = os.path.join(a.bundle, "eval", "A", "base_zoom_black", "seed0", "per_image.csv"); pb = os.path.join(a.bundle, "eval", "A", "base", "seed0", "per_image.csv")
    if os.path.exists(pz) and os.path.exists(pb):
        z = pd.read_csv(pz).set_index(["dataset", "image"]).dice; b0 = pd.read_csv(pb).set_index(["dataset", "image"]).dice
        dd = d.set_index(["dataset", "image"]).join((z - b0).rename("gain_zb")).reset_index(); dd = dd[dd.dataset.isin(["ColonDB", "ETIS"]) & dd.gain_zb.notna()]
        kn(); kn("## D7. Is the base_zoom_black gain (seed 0, per picture) related to picture properties? Spearman rho [n = %d pictures ColonDB+ETIS]" % len(dd)); kn("| property | rho | p |"); kn("|---|---|---|")
        from scipy.stats import spearmanr
        for c in ["black_frac", "black_border_frac", "sat_frac", "L", "hf_ratio", "area", "lesion_dE", "edge_grad"]:
            m = dd[[c, "gain_zb"]].dropna(); rho, p = spearmanr(m[c], m.gain_zb); kn(f"| {c} | {rho:+.3f} | {p:.3f} |")
    # 8 ClinicDB sequence structure
    x = d[d.dataset == "ClinicDB612"]; g = x.groupby("cluster").dice; k_ = g.ngroups; n_ = len(x); ssb = (g.size() * (g.mean() - x.dice.mean()) ** 2).sum(); ssw = ((x.dice - g.transform("mean")) ** 2).sum()
    msb, msw = ssb / (k_ - 1), ssw / (n_ - k_); n0 = (n_ - (g.size() ** 2).sum() / n_) / (k_ - 1); icc = (msb - msw) / (msb + (n0 - 1) * msw)
    groups = {c: gg.dice.to_numpy() for c, gg in x.groupby("cluster")}; names_ = list(groups)
    ps = [np.concatenate([groups[c] for c in rng.choice(names_, len(names_), replace=True)]).mean() for _ in range(5000)]      # clusters resampled WITH replacement, multiplicity kept
    ids = [rng.choice(x.dice.to_numpy(), n_, replace=True).mean() for _ in range(5000)]
    kn(); kn(f"## D8. ClinicDB612 has {k_} sequences; intraclass correlation of Dice within a sequence = {icc:.2f}; 95% CI of mean Dice: sequence-resampled [{np.percentile(ps, 2.5):.3f},{np.percentile(ps, 97.5):.3f}] vs picture-resampled [{np.percentile(ids, 2.5):.3f},{np.percentile(ids, 97.5):.3f}]")
    # 9 seed disagreement
    if "seed_disagree" in d:
        kn(); kn("## D9. Disagreement between training seeds (1 - mean pairwise Dice of the binary masks) by lesion size"); kn("| set | " + " | ".join(names) + " |"); kn("|---|" + "---|" * len(names))
        for s_ in SETS: kn(f"| {s_} | " + " | ".join(f"{d[(d.dataset == s_) & (d.bin == nm)].seed_disagree.mean():.3f}" if ((d.dataset == s_) & (d.bin == nm)).sum() >= 5 else "-" for nm in names) + " |")
    open(os.path.join(a.out, "diag_key_numbers.md"), "w", encoding="utf-8").write("\n".join(KN) + "\n"); print("\n".join(KN))


if __name__ == "__main__":
    main()
