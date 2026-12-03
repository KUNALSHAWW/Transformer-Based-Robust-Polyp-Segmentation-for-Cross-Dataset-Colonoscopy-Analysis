"""Qualitative atlas from diag_per_image.csv: worst cases chosen by a RULE (no cherry-picking by eye).
green contour = ground truth, red contour = prediction of the saved binary mask (base, one seed).
python analysis_atlas.py --data_root <prepared> --bundle <bundle> --diag <diag_per_image.csv> --out <folder> [--seed 0] [--n 8]
Panels: for each (set, size rule) the n lowest-Dice pictures AND n pictures at the median Dice (to see what 'typical' looks like)."""
import argparse, os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splits import get_protocol

RULES = [("ColonDB", "area >= 0.12", lambda d: d.area >= .12), ("ColonDB", "area < 0.01", lambda d: d.area < .01), ("ETIS", "area < 0.01", lambda d: d.area < .01), ("Kvasir120", "area >= 0.12", lambda d: d.area >= .12)]


def contour_overlay(img, gt, pred, w=300):
    f = w / img.shape[1]; img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); out = img.copy()
    for m, col in ((gt, (0, 255, 0)), (pred, (255, 0, 0))):
        m = cv2.resize(m.astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(out, cs, -1, col, 2)
    return out


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True) for k in ("data_root", "bundle", "diag", "out")]
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=8); ap.add_argument("--variant", default="base"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = pd.read_csv(a.diag); tests = get_protocol(a.data_root, "A")[1]; col = f"dice_s{a.seed}"
    for s_, nm, rule in RULES:
        x = d[(d.dataset == s_)]; x = x[rule(x)].sort_values(col)
        if len(x) < 2 * a.n: continue
        picks = list(x.head(a.n).image) + list(x.iloc[len(x) // 2 - a.n // 2: len(x) // 2 + a.n // 2].image); items = {i["name"]: i for i in tests[s_]}
        fig, ax = plt.subplots(4, a.n // 2 * 1 + a.n // 2, figsize=(2.6 * a.n, 11)) if False else plt.subplots(4, a.n // 2, figsize=(3.1 * a.n // 2, 11))
        for k, name in enumerate(picks):
            it = items[name]; img = cv2.cvtColor(cv2.imread(it["img"]), cv2.COLOR_BGR2RGB); gt = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE) > 127
            p = cv2.imread(os.path.join(a.bundle, "eval", "A", a.variant, f"seed{a.seed}", "preds", s_, name + ".png"), cv2.IMREAD_GRAYSCALE) > 127
            r = d[(d.dataset == s_) & (d.image.astype(str) == str(name))].iloc[0]; axx = ax.flat[k]; axx.imshow(contour_overlay(img, gt, p)); axx.axis("off")
            axx.set_title(f"{name}  area {100 * r.area:.1f}%  Dice {r[col]:.2f}", fontsize=7)
        fig.suptitle(f"{s_}, {nm}: top two rows = {a.n} lowest Dice, bottom two rows = {a.n} around the median (green = truth, red = prediction)", fontsize=9)
        plt.tight_layout(); fn = os.path.join(a.out, f"atlas_{s_}_{nm.replace(' ', '').replace('>=', 'ge').replace('<', 'lt')}.png"); plt.savefig(fn, dpi=110); plt.close(); print("wrote", fn)


if __name__ == "__main__":
    main()
