"""Dataset fingerprint: sha256 of every image / mask / split file that Protocol A uses, grouped, plus the EXACT fold membership of the five training folds, plus one overall hash.
  python dataset_fingerprint.py make  <data_root> <out.json>
  python dataset_fingerprint.py check <data_root> <expected.json>      exit code 1 and a list of the differing groups if anything differs
Only the file CONTENT and the relative path count (not timestamps). Groups: the three image folders and the split files of Protocol A (splits/ is no longer skipped:
two different valid splits must not pass), and `folds_A` = for each of the 5 folds the sha256 of the ordered train names and of the ordered validation names (needs splits.py + scikit-learn,
so the fold assignment itself is frozen, not only the files it is made from)."""
import hashlib, json, os, sys

ONLY = ["Kvasir-SEG", "CVC-ClinicDB", "PraNet_TestDataset"]
SPLIT_FILES = ["splits/kvasir_official_train.txt", "splits/kvasir_official_val.txt", "splits/clinicdb_sequences.csv"]


def _file_hash(p):
    fh = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): fh.update(b)
    return fh.hexdigest()


def groups(root):
    g = {}
    for top in sorted(ONLY):
        base = os.path.join(root, top); files = [os.path.join(dp, f) for dp, _, fs in os.walk(base) for f in fs]
        h, n, size = hashlib.sha256(), 0, 0
        for p in sorted(files, key=lambda x: os.path.relpath(x, root).replace(os.sep, "/")):
            h.update((os.path.relpath(p, root).replace(os.sep, "/") + ":" + _file_hash(p) + "\n").encode()); n += 1; size += os.path.getsize(p)
        g[top] = dict(files=n, bytes=size, sha256=h.hexdigest())
    h = hashlib.sha256()
    for rel in SPLIT_FILES:
        h.update((rel + ":" + _file_hash(os.path.join(root, rel)) + "\n").encode())
    g["splits_protocolA"] = dict(files=len(SPLIT_FILES), bytes=sum(os.path.getsize(os.path.join(root, r)) for r in SPLIT_FILES), sha256=h.hexdigest())
    return g


def folds_A(root):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from splits import get_protocol, make_folds
    pool, _ = get_protocol(root, "A"); out = []
    for tr, va in make_folds(pool, "A"):
        key = lambda idx: hashlib.sha256(chr(10).join(pool[i]["name"] + "|" + pool[i]["dataset"] for i in idx).encode()).hexdigest()
        out.append(dict(n_train=len(tr), n_val=len(va), train_sha256=key(tr), val_sha256=key(va)))
    return out


def make(root, out):
    g = groups(root); f = folds_A(root)
    total = hashlib.sha256((json.dumps(f, sort_keys=True) + "".join(f"{k}:{v['sha256']}\n" for k, v in sorted(g.items()))).encode()).hexdigest()
    json.dump(dict(groups=g, folds_A=f, overall=total), open(out, "w"), indent=1); print("fingerprint", total[:16], {k: v["files"] for k, v in g.items()}, "folds:", [(x["n_train"], x["n_val"]) for x in f])


def check(root, exp_path):
    exp = json.load(open(exp_path)); g = groups(root); bad = [k for k in sorted(set(g) | set(exp["groups"])) if g.get(k) != exp["groups"].get(k)]
    if folds_A(root) != exp["folds_A"]: bad.append("folds_A (fold membership)")
    print("dataset fingerprint:", "IDENTICAL to the frozen one (images, split files and fold membership)" if not bad else "DIFFERENT in " + ", ".join(bad)); return not bad


if __name__ == "__main__":
    if sys.argv[1] == "make": make(sys.argv[2], sys.argv[3])
    else: sys.exit(0 if check(sys.argv[2], sys.argv[3]) else 1)
