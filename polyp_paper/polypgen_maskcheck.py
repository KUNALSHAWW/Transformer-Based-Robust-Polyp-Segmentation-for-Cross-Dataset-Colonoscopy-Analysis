"""Why do ~125 of 1,536 PolypGen single frames have an EMPTY ground truth after our loader?  (CSV output only, no pictures leave the session)

For every single / positive-sequence frame: raw mask statistics, and the mask after the reader's shrink to max side 768 (nearest-neighbour, as in
evaluate_extra.read). Tells apart: (a) the raw mask is really empty, (b) the mask has only low gray values (<=127, lost by the threshold),
(c) the mask is tiny and nearest-neighbour shrinking erased it, (d) picture and mask sizes differ.
python polypgen_maskcheck.py <polypgen_root> <out.csv>"""
import os, sys, csv, collections
import numpy as np, cv2
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polypgen import items

MAXS = 768


def shrink(m, max_side=MAXS, interp=cv2.INTER_NEAREST):
    if max(m.shape) <= max_side:
        return m
    f = max_side / max(m.shape); sz = (int(round(m.shape[1] * f)), int(round(m.shape[0] * f)))
    return cv2.resize(m, sz, interpolation=interp)


def main(root, out):
    rows = []
    for it in items(root):
        if it["kind"] not in ("single", "seq_pos", "single_nomask", "seq_empty") or it["mask"] is None:
            continue
        m = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE); im = cv2.imread(it["img"])
        if m is None:
            rows.append(dict(kind=it["kind"], group=it["group"], name=it["name"], unreadable=1)); continue
        b = (m > 127).astype(np.uint8)
        rows.append(dict(kind=it["kind"], group=it["group"], name=it["name"], unreadable=0, H=m.shape[0], W=m.shape[1], same_size=int(im is not None and im.shape[:2] == m.shape),
                         mask_max=int(m.max()), n_gt0=int((m > 0).sum()), n_gt127=int(b.sum()), n_gt127_frac=float(b.mean()),
                         n_small_nearest=int(shrink(b).sum()), n_small_area_gt127=int((shrink(m.astype(np.float32), interp=cv2.INTER_AREA) > 127).sum()),
                         ncomp=int(ndimage.label(b)[1])))
    keys = sorted({k for r in rows for k in r}); w = csv.DictWriter(open(out, "w", newline=""), fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "masks written to", out)
    for kind in ("single", "single_nomask", "seq_pos"):
        sub = [r for r in rows if r["kind"] == kind and not r.get("unreadable")]
        if not sub: continue
        print(f"\n== {kind}: {len(sub)} masks")
        by = collections.defaultdict(list)
        for r in sub: by[r["group"] if kind != "seq_pos" else "all sequences"].append(r)
        print("group | n | raw empty (>127) | only low gray (0<v<=127, none >127) | tiny: raw>0 but erased by nearest shrink | size mismatch | median raw area px | median mask max")
        for g, v in sorted(by.items()):
            n = len(v); e = sum(r["n_gt127"] == 0 for r in v); low = sum(r["n_gt127"] == 0 and r["n_gt0"] > 0 for r in v)
            er = sum(r["n_gt127"] > 0 and r["n_small_nearest"] == 0 for r in v); mis = sum(r["same_size"] == 0 for r in v)
            print(f"{g} | {n} | {e} | {low} | {er} | {mis} | {int(np.median([r['n_gt127'] for r in v]))} | {int(np.median([r['mask_max'] for r in v]))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
