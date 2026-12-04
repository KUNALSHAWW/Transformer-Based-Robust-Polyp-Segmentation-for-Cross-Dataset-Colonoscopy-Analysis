"""PolypGen mask integrity check: why do ~125 of 1,536 single frames and ~515 of 2,225 positive-sequence frames have an EMPTY ground truth after our loader?
CSV output only: no pictures leave the session. Run on single frames AND positive sequences, with mutually exclusive reason codes:
  MISSING_MASK              no mask file found for an image listed as positive (nearest file names in the masks folder are printed)
  DECODE_FAILED             a mask file exists but cannot be read
  SHAPE_MISMATCH            picture and mask have different native sizes
  RAW_ALL_ZERO              the native mask has no pixel above 0
  LOW_INTENSITY_FOREGROUND  the native mask has pixels above 0 but none above 127 (lost by the >127 threshold)
  ERASED_BY_RESIZE          the native binary mask is non-empty but empty after the reader's shrink (max side 768, nearest-neighbour, scale computed from the PICTURE like evaluate_extra.read)
  VALID_NONEMPTY            the mask survives all steps
The code never looks at any model output, so the audit cannot favour either method.
python polypgen_maskcheck.py <polypgen_root> <out.csv>"""
import os, sys, csv, glob, collections
import numpy as np, cv2
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polypgen import items

MAXS = 768


def shrink_like_reader(img_shape, b):
    """exactly the reader's operation: scale from the PICTURE size, nearest-neighbour on the binary mask"""
    if max(img_shape[:2]) <= MAXS:
        return b
    f = MAXS / max(img_shape[:2]); sz = (int(round(img_shape[1] * f)), int(round(img_shape[0] * f)))
    return cv2.resize(b.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST)


def nearby(it):
    mdir = os.path.dirname(it["mask"]) if it.get("mask") else None
    if mdir is None:
        stem = os.path.splitext(os.path.basename(it["img"]))[0]
        c = it["group"]
        cand = glob.glob(os.path.join(os.path.dirname(os.path.dirname(it["img"])), "masks_*")) or glob.glob(os.path.join(os.path.dirname(it["img"]).replace("images_", "masks_")))
        mdir = cand[0] if cand else None
    if not mdir or not os.path.isdir(mdir):
        return ""
    stem = os.path.splitext(os.path.basename(it["img"]))[0]
    return ";".join(sorted(f for f in os.listdir(mdir) if stem[:12] in f)[:3])


def main(root, out):
    rows = []
    for it in items(root):
        if it["kind"] not in ("single", "single_nomask", "seq_pos", "seq_empty"):
            continue
        r = dict(kind=it["kind"], group=it["group"], name=it["name"], stratum=it["stratum"])   # stratum = frozen analysis group (polypgen.stratum_of; uses the box file for sequence frames)
        im = cv2.imread(it["img"])
        if it["mask"] is None:
            r.update(reason="MISSING_MASK", similar_files=nearby(it)); rows.append(r); continue
        m = cv2.imread(it["mask"], cv2.IMREAD_GRAYSCALE)
        if m is None or im is None:
            r.update(reason="DECODE_FAILED"); rows.append(r); continue
        b = (m > 127).astype(np.uint8); small = shrink_like_reader(im.shape, b)
        r.update(H=im.shape[0], W=im.shape[1], mask_H=m.shape[0], mask_W=m.shape[1], mask_max=int(m.max()), n_gt0=int((m > 0).sum()), n_gt127=int(b.sum()), n_gt127_frac=float(b.mean()),
                 n_after_reader_shrink=int(small.sum()), ncomp=int(ndimage.label(b, structure=np.ones((3, 3), int))[1]))
        if im.shape[:2] != m.shape: r["reason"] = "SHAPE_MISMATCH"
        elif r["n_gt0"] == 0: r["reason"] = "RAW_ALL_ZERO"
        elif r["n_gt127"] == 0: r["reason"] = "LOW_INTENSITY_FOREGROUND"
        elif r["n_after_reader_shrink"] == 0: r["reason"] = "ERASED_BY_RESIZE"
        else: r["reason"] = "VALID_NONEMPTY"
        rows.append(r)
    keys = sorted({k for r in rows for k in r}); w = csv.DictWriter(open(out, "w", newline=""), fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "records written to", out)
    codes = ["VALID_NONEMPTY", "RAW_ALL_ZERO", "LOW_INTENSITY_FOREGROUND", "ERASED_BY_RESIZE", "SHAPE_MISMATCH", "MISSING_MASK", "DECODE_FAILED"]
    for kind in ("single", "single_nomask", "seq_pos", "seq_empty"):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub: continue
        print(f"\n== {kind}: {len(sub)} records")
        by = collections.defaultdict(list)
        for r in sub: by[r["group"] if kind.startswith("single") else "all sequences"].append(r)
        print("group | n | " + " | ".join(codes) + " | median native foreground px | median mask max")
        for g, v in sorted(by.items()):
            c = collections.Counter(r["reason"] for r in v); ng = [r["n_gt127"] for r in v if "n_gt127" in r]
            print(f"{g} | {len(v)} | " + " | ".join(str(c.get(k, 0)) for k in codes) + f" | {int(np.median(ng)) if ng else '-'} | {int(np.median([r['mask_max'] for r in v if 'mask_max' in r])) if ng else '-'}")
    miss = [r for r in rows if r["reason"] == "MISSING_MASK"]
    for r in miss[:10]: print("MISSING_MASK:", r["name"], "similar files:", r.get("similar_files", ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
