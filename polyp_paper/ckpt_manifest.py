"""Checkpoint integrity across Kaggle sessions. For every finished fold of the KEPT runs it records size + sha256 of best.pt, oof_probs.npz and the fold's manifest.json.
  python ckpt_manifest.py write  <runs_dir> <manifest.json> <run1> <run2> ...      run = protocol/variant/seedN, e.g. A/base/seed3   (adds to an existing manifest)
  python ckpt_manifest.py verify <runs_dir> <manifest.json> [--kept run1 run2 ...] [--final]
        every listed file must exist with the same size and hash (exit code 1 otherwise).
        --kept : every FINISHED fold (manifest.json present) of these runs must also be LISTED in the manifest (an empty or incomplete manifest is refused)
        --final: all kept runs must have all 5 folds finished and exactly 3 x 5 x len(kept) entries (150 for the 10 primary runs)
A fold counts as finished when its manifest.json exists; a finished fold of a kept run MUST have all three files."""
import hashlib, json, os, sys

FILES = ("best.pt", "oof_probs.npz", "manifest.json")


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
            for fn in FILES:
                p = os.path.join(d, fn); assert os.path.exists(p), f"finished fold without {fn}: {p}"
                key = f"{r}/fold{f}/{fn}"
                if key in man and man[key]["size"] == os.path.getsize(p): continue          # already recorded, keep the old hash (verify checks it)
                man[key] = dict(size=os.path.getsize(p), sha256=sha(p))
    json.dump(man, open(out, "w"), indent=1, sort_keys=True)
    print(f"checkpoint manifest: {len(man)} files, {sum(v['size'] for v in man.values()) / 1e9:.2f} GB -> {out}")


def verify(runs, man_path, kept=None, final=False):
    man = json.load(open(man_path)); bad = []
    for k, v in man.items():
        p = os.path.join(runs, k)
        if not os.path.exists(p): bad.append(("MISSING", k)); continue
        if os.path.getsize(p) != v["size"] or sha(p) != v["sha256"]: bad.append(("CHANGED", k))
    n_fin = 0
    for r in kept or []:
        for f in range(5):
            if not os.path.exists(os.path.join(runs, r, f"fold{f}", "manifest.json")):
                if final: bad.append(("UNFINISHED FOLD", f"{r}/fold{f}"))
                continue
            n_fin += 1
            for fn in FILES:
                if f"{r}/fold{f}/{fn}" not in man: bad.append(("NOT LISTED IN MANIFEST", f"{r}/fold{f}/{fn}"))
    if final and kept is not None and len(man) != 3 * 5 * len(kept): bad.append(("WRONG NUMBER OF ENTRIES", f"{len(man)} listed, {3 * 5 * len(kept)} expected"))
    print(f"checkpoint verify: {len(man) - sum(1 for b in bad if b[0] in ('MISSING', 'CHANGED'))} of {len(man)} listed files intact; finished folds of kept runs: {n_fin}"); [print("  ", *b) for b in bad[:20]]
    return not bad


if __name__ == "__main__":
    if sys.argv[1] == "write": write(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        a = sys.argv[4:]; final = "--final" in a; a = [x for x in a if x != "--final"]
        kept = a[a.index("--kept") + 1:] if "--kept" in a else None
        sys.exit(0 if verify(sys.argv[2], sys.argv[3], kept, final) else 1)
