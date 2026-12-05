"""Strict completeness checks for result files (no torch needed). A result counts as finished ONLY if it was made with exactly the checkpoints and out-of-fold files listed in the
checkpoint manifest AND its per-image table is complete (expected images, unique, finite metrics, right protocol/variant/seed).
  eval_ok(eval_root, p, v, s, man, expected_sets)      Protocol-A evaluation  (<eval_root>/<p>/<v>/seed<s>/summary.json + per_image.csv)
  polypgen_ok(eval_x, p, v, s, man)                     PolypGen evaluation    (<eval_x>/polypgen/<p>_<v>_s<s>/meta.json + per_image.csv)
Both return (ok, reason); ok is False for anything missing, empty, truncated, duplicated or non-finite."""
import json, os
import numpy as np, pandas as pd

PRIMARY_SETS = {"Kvasir120": 120, "ClinicDB612": 612, "ColonDB": 380, "ETIS": 196}      # CVC-300 and '+overlay' rows are kept in the file but never counted here


def _hashes_ok(man, p, v, s, ck, oof):
    if not isinstance(man, dict) or not man: return False, "empty or missing checkpoint manifest"
    if not isinstance(ck, dict) or not isinstance(oof, dict): return False, "result file has no checkpoint / out-of-fold hashes"
    for k in range(5):
        for fn, d in (("best.pt", ck), ("oof_probs.npz", oof)):
            e, got = man.get(f"{p}/{v}/seed{s}/fold{k}/{fn}"), d.get(f"fold{k}")
            if e is None or got is None: return False, f"fold{k} {fn}: hash missing in manifest or result"
            if e["sha256"] != got: return False, f"fold{k} {fn}: hash differs from the manifest"
    return True, ""


def _finite01(x):
    x = pd.to_numeric(x, errors="coerce").to_numpy(float)
    return bool(len(x) and np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all())


def eval_ok(eval_root, p, v, s, man, expected_sets=None):
    d = os.path.join(eval_root, p, v, f"seed{s}"); sf, pf = os.path.join(d, "summary.json"), os.path.join(d, "per_image.csv")
    if not os.path.exists(sf): return False, "no summary.json"
    try: sm = json.load(open(sf))
    except Exception as ex: return False, f"summary.json unreadable ({type(ex).__name__})"
    ok, why = _hashes_ok(man, p, v, s, sm.get("ckpt_sha256"), sm.get("oof_sha256"))
    if not ok: return False, why
    if not os.path.exists(pf): return False, "no per_image.csv"
    try: df = pd.read_csv(pf)
    except Exception as ex: return False, f"per_image.csv unreadable ({type(ex).__name__})"
    for c in ("dataset", "image", "protocol", "variant", "seed", "dice", "dice_t45", "dice_t50"):
        if c not in df: return False, f"column {c} missing"
    if not ((df.protocol == p).all() and (df.variant == v).all() and (df.seed == s).all()): return False, "protocol / variant / seed inside the table differ from the requested run"
    for name, n in PRIMARY_SETS.items():
        x = df[df.dataset == name]
        if len(x) != n or x.image.nunique() != n: return False, f"{name}: {len(x)} rows / {x.image.nunique()} unique images, expected {n}"
        if expected_sets is not None and set(x.image.astype(str)) != set(expected_sets[name]): return False, f"{name}: image identities differ from the frozen test set"
        for c in ("dice", "dice_t45", "dice_t50"):
            if not _finite01(x[c]): return False, f"{name}: {c} not finite in [0,1]"
    return True, ""


def polypgen_ok(eval_x, p, v, s, man):
    import polypgen as pg
    d = os.path.join(eval_x, "polypgen", f"{p}_{v}_s{s}"); mf, pf = os.path.join(d, "meta.json"), os.path.join(d, "per_image.csv")
    if not os.path.exists(mf): return False, "no meta.json"
    try: meta = json.load(open(mf))
    except Exception as ex: return False, f"meta.json unreadable ({type(ex).__name__})"
    ok, why = _hashes_ok(man, p, v, s, meta.get("ckpt_sha256"), meta.get("oof_sha256"))
    if not ok: return False, why
    if meta.get("n_models") != 5 or not isinstance(meta.get("thr"), (int, float)) or not 0 < meta["thr"] < 1: return False, "meta: n_models != 5 or no valid threshold"
    if not os.path.exists(pf): return False, "no per_image.csv"
    try: df = pd.read_csv(pf)
    except Exception as ex: return False, f"per_image.csv unreadable ({type(ex).__name__})"
    for c in ("config", "stratum", "dataset", "image", "protocol", "variant", "seed", "dice", "pred_any", "dice_t45", "dice_t50", "H", "W"):
        if c not in df: return False, f"column {c} missing"
    df = df[df.config == "raw"]
    if not ((df.protocol == p).all() and (df.variant == v).all() and (df.seed == s).all()): return False, "protocol / variant / seed inside the table differ from the requested run"
    if len(df) != sum(pg.EXPECTED_STRATA.values()) or df.image.nunique() != len(df): return False, f"{len(df)} raw rows / {df.image.nunique()} unique frames, expected {sum(pg.EXPECTED_STRATA.values())}"
    if df.stratum.value_counts().to_dict() != pg.EXPECTED_STRATA: return False, "stratum counts differ from the frozen release"
    if pg.frames_sha256(zip(df.image.astype(str), df.stratum, df.dataset.astype(str))) != pg.EXPECTED_FRAMES_SHA256: return False, "frame identities differ from the frozen release"
    pos = df[df.stratum.isin(["single_valid", "seq_valid"])]
    for c in ("dice", "dice_t45", "dice_t50"):
        if not _finite01(pos[c]): return False, f"positive frames: {c} not finite in [0,1]"
    if not pd.to_numeric(df[df.stratum == "neg"].pred_any, errors="coerce").isin([0, 1]).all(): return False, "negative frames: pred_any is not 0/1"
    return True, ""
