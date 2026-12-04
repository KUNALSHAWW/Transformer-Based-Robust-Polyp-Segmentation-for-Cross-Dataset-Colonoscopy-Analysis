"""Dataset fingerprint: sha256 of every image / mask / split file under the data folder, grouped per top-level folder, plus one overall hash.
  python dataset_fingerprint.py make  <data_root> <out.json>
  python dataset_fingerprint.py check <data_root> <expected.json>      exit code 1 and a list of the differing groups if anything differs
Only the file CONTENT and the relative path count (not timestamps)."""
import hashlib, json, os, sys

# only the folders that Protocol A needs (Kvasir-SEG for training, the five zero-shot test sets, ClinicDB for Protocol A's ClinicDB612 test); splits/ is derived and not hashed
ONLY = ["Kvasir-SEG", "CVC-ClinicDB", "PraNet_TestDataset"]


def groups(root):
    g = {}
    for top in sorted(os.listdir(root)):
        if top not in ONLY: continue
        base = os.path.join(root, top); files = [base] if os.path.isfile(base) else [os.path.join(dp, f) for dp, _, fs in os.walk(base) for f in fs]
        h, n, size = hashlib.sha256(), 0, 0
        for p in sorted(files, key=lambda x: os.path.relpath(x, root).replace(os.sep, "/")):
            fh = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""): fh.update(b)
            h.update((os.path.relpath(p, root).replace(os.sep, "/") + ":" + fh.hexdigest() + "\n").encode()); n += 1; size += os.path.getsize(p)
        g[top] = dict(files=n, bytes=size, sha256=h.hexdigest())
    return g


def make(root, out):
    g = groups(root); total = hashlib.sha256("".join(f"{k}:{v['sha256']}\n" for k, v in sorted(g.items())).encode()).hexdigest()
    json.dump(dict(groups=g, overall=total), open(out, "w"), indent=1); print("fingerprint", total[:16], {k: v["files"] for k, v in g.items()})


def check(root, exp_path):
    exp = json.load(open(exp_path)); g = groups(root); bad = [k for k in sorted(set(g) | set(exp["groups"])) if g.get(k) != exp["groups"].get(k)]
    print("dataset fingerprint:", "IDENTICAL to the frozen one" if not bad else "DIFFERENT in " + ", ".join(bad)); return not bad


if __name__ == "__main__":
    if sys.argv[1] == "make": make(sys.argv[2], sys.argv[3])
    else: sys.exit(0 if check(sys.argv[2], sys.argv[3]) else 1)
