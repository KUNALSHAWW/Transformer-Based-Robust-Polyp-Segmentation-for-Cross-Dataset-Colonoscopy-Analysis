"""Checkpoint integrity across Kaggle sessions. For every finished fold of the KEPT runs it records size + sha256 of best.pt and oof_probs.npz.
  python ckpt_manifest.py write  <runs_dir> <manifest.json> <run1> <run2> ...      run = protocol/variant/seedN, e.g. A/base/seed3   (adds to an existing manifest)
  python ckpt_manifest.py verify <runs_dir> <manifest.json>                         every listed file must exist with the same size and hash; exit code 1 otherwise
A fold counts as finished when its manifest.json exists; a finished fold of a kept run MUST have both files."""
import hashlib, json, os, sys


def sha(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""): h.update(b)
    return h.hexdigest()


def write(runs, out, kept):
    man = json.load(open(out)) if os.path.exists(out) else {}
    for r in kept:
        for f in range(5):
            d = os.path.join(runs, r, f"fold{f}")
            if not os.path.exists(os.path.join(d, "manifest.json")): continue
            for fn in ("best.pt", "oof_probs.npz"):
                p = os.path.join(d, fn); assert os.path.exists(p), f"finished fold without {fn}: {p}"
                key = f"{r}/fold{f}/{fn}"
                if key in man and man[key]["size"] == os.path.getsize(p): continue          # already recorded, keep the old hash (verify checks it)
                man[key] = dict(size=os.path.getsize(p), sha256=sha(p))
    json.dump(man, open(out, "w"), indent=1, sort_keys=True)
    print(f"checkpoint manifest: {len(man)} files, {sum(v['size'] for v in man.values()) / 1e9:.2f} GB -> {out}")


def verify(runs, man_path):
    man = json.load(open(man_path)); bad = []
    for k, v in man.items():
        p = os.path.join(runs, k)
        if not os.path.exists(p): bad.append(("MISSING", k)); continue
        if os.path.getsize(p) != v["size"] or sha(p) != v["sha256"]: bad.append(("CHANGED", k))
    print(f"checkpoint verify: {len(man) - len(bad)} of {len(man)} files intact"); [print("  ", *b) for b in bad[:20]]
    return not bad


if __name__ == "__main__":
    if sys.argv[1] == "write": write(sys.argv[2], sys.argv[3], sys.argv[4:])
    else: sys.exit(0 if verify(sys.argv[2], sys.argv[3]) else 1)
