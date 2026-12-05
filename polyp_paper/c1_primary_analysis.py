"""FROZEN decision gate of the confirmation run C1 v1.1 (rule text: CLAIMS.md "FROZEN 2026-12-04" and freeze_v1_1/FREEZE_v1_1.md; implemented 2026-12-05, amendment 1, before any seed 3-7 result exists).
Input : <eval_root> with A/base/seed{3..7}/{summary.json,per_image.csv} and A/base_zoom_black/seed{3..7}/{summary.json,per_image.csv}   (made by evaluate.py; the `eval` folder of the Kaggle output)
Output: c1_result.json + c1_result.md with PASS / FAIL and every number behind it.
python c1_primary_analysis.py <eval_root> <out_dir>      |      python c1_primary_analysis.py --selftest

RULE (unchanged from the freeze): d_s = mean Dice over the pooled ColonDB + ETIS pictures (380 + 196 = 576, each picture one observation) of base_zoom_black minus base, seed s = 3..7,
each method at its OWN out-of-fold threshold (the Dice column of the evaluation). PASS only if ALL: (1) d_s > 0 for all five seeds (exact one-sided paired sign test, p = 1/32);
(2) mean d_s >= +0.006 AND median d_s >= +0.006; (3) the seed-mean difference on ColonDB > 0 and on ETIS > 0; (4) the seed-mean difference on Kvasir120 >= -0.005 and on ClinicDB612 >= -0.005.
CVC-300 and the '+overlay' rows are ignored. Supporting controls (never decisive): the same d_s computed from the maps at the common thresholds .45 and .50 (dice_t45, dice_t50).
INPUT VALIDATION: every file must have exactly 120 / 612 / 380 / 196 unique pictures in the four sets, the same picture identities in all ten files, finite Dice values in [0,1],
protocol / variant / seed matching the folder, and five checkpoint hashes in summary.json; anything else is refused (no label is produced)."""
import json, math, os, sys
import numpy as np, pandas as pd

SEEDS = [3, 4, 5, 6, 7]; BASE, NEW = "base", "base_zoom_black"
SETS = {"Kvasir120": 120, "ClinicDB612": 612, "ColonDB": 380, "ETIS": 196}
MIN_MEAN, GUARD = 0.006, -0.005


def load(root, v, s):
    d = os.path.join(root, "A", v, f"seed{s}"); df = pd.read_csv(os.path.join(d, "per_image.csv")); sm = json.load(open(os.path.join(d, "summary.json")))
    tag = f"{v} seed {s}"
    ck = sm.get("ckpt_sha256"); assert isinstance(ck, dict) and sorted(ck) == [f"fold{k}" for k in range(5)] and all(isinstance(x, str) and len(x) == 64 for x in ck.values()), f"{tag}: five checkpoint hashes missing in summary.json"
    for c in ("dataset", "image", "protocol", "variant", "seed", "dice", "dice_t45", "dice_t50"): assert c in df, f"{tag}: column {c} missing"
    assert (df.protocol == "A").all() and (df.variant == v).all() and (df.seed == s).all(), f"{tag}: protocol / variant / seed differ from the folder"
    out = {}
    for name, n in SETS.items():
        x = df[df.dataset == name]; assert len(x) == n and x.image.nunique() == n, f"{tag}: {name} has {len(x)} rows / {x.image.nunique()} unique pictures, expected {n}"
        for c in ("dice", "dice_t45", "dice_t50"):
            y = pd.to_numeric(x[c], errors="coerce"); assert np.isfinite(y).all() and y.between(0, 1).all(), f"{tag}: {name} {c} not finite in [0,1]"
        out[name] = x.set_index("image")
    return out


def pooled(d, col):
    return float(np.concatenate([d["ColonDB"][col].to_numpy(float), d["ETIS"][col].to_numpy(float)]).mean())


def sign_p(k, n=5):
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def analyse(root):
    R = {v: {s: load(root, v, s) for s in SEEDS} for v in (BASE, NEW)}
    ref = R[BASE][SEEDS[0]]
    for v in R:
        for s in SEEDS:
            for name in SETS: assert R[v][s][name].index.equals(ref[name].index), f"{v} seed {s}: {name} picture identities differ from the other files"
    res = dict(rule="C1 v1.1", seeds=SEEDS)
    d_s = {s: pooled(R[NEW][s], "dice") - pooled(R[BASE][s], "dice") for s in SEEDS}; vals = np.array([d_s[s] for s in SEEDS])
    per_set = {n: {s: float(R[NEW][s][n]["dice"].mean() - R[BASE][s][n]["dice"].mean()) for s in SEEDS} for n in SETS}; set_mean = {n: float(np.mean(list(per_set[n].values()))) for n in SETS}
    k = int((vals > 0).sum())
    conds = dict(c1_all_five_positive=bool(k == 5), c2_mean_ge=bool(vals.mean() >= MIN_MEAN), c2_median_ge=bool(np.median(vals) >= MIN_MEAN),
                 c3_colondb_pos=bool(set_mean["ColonDB"] > 0), c3_etis_pos=bool(set_mean["ETIS"] > 0), c4_kvasir_guard=bool(set_mean["Kvasir120"] >= GUARD), c4_clinicdb_guard=bool(set_mean["ClinicDB612"] >= GUARD))
    res.update(d_s={s: round(d_s[s], 5) for s in SEEDS}, mean_d=round(float(vals.mean()), 5), median_d=round(float(np.median(vals)), 5), n_positive=k, sign_test_p_one_sided=sign_p(k),
               per_set_seed_mean={n: round(v, 5) for n, v in set_mean.items()}, per_set_by_seed={n: {s: round(v, 5) for s, v in d.items()} for n, d in per_set.items()},
               conditions=conds, verdict="PASS" if all(conds.values()) else "FAIL")
    res["controls_common_threshold"] = {c: {"d_s": {s: round(pooled(R[NEW][s], c) - pooled(R[BASE][s], c), 5) for s in SEEDS}} for c in ("dice_t45", "dice_t50")}
    for c in res["controls_common_threshold"].values(): c["n_positive"] = int(sum(v > 0 for v in c["d_s"].values())); c["mean"] = round(float(np.mean(list(c["d_s"].values()))), 5)
    return res


def write(res, out):
    os.makedirs(out, exist_ok=True); json.dump(res, open(os.path.join(out, "c1_result.json"), "w"), indent=1)
    L = [f"# C1 v1.1 result: **{res['verdict']}**" + ("" if res["verdict"] == "PASS" else "  (wording: did not satisfy the prespecified replication criterion)"), "",
         f"mean d_s = {res['mean_d']:+.4f}, median d_s = {res['median_d']:+.4f}, positive seeds {res['n_positive']}/5, exact one-sided sign test p = {res['sign_test_p_one_sided']:.5f}", "",
         "| seed | d_s (pooled ColonDB+ETIS) |", "|---|---|"] + [f"| {s} | {res['d_s'][s]:+.4f} |" for s in SEEDS] + ["", "Seed-mean difference per set: " + json.dumps(res["per_set_seed_mean"]), "",
         "Conditions: " + json.dumps(res["conditions"]), "", "Controls at common thresholds (not decisive): " + json.dumps(res["controls_common_threshold"])]
    open(os.path.join(out, "c1_result.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def selftest():
    import tempfile
    rng = np.random.default_rng(1); tmp = tempfile.mkdtemp()
    names = {n: [f"{n}_{i}" for i in range(c)] for n, c in SETS.items()}; base = {n: rng.uniform(.3, .9, len(v)) for n, v in names.items()}

    def make(root, eff, tamper=None):
        for v in (BASE, NEW):
            for s in SEEDS:
                d = f"{root}/A/{v}/seed{s}"; os.makedirs(d, exist_ok=True); rows = []
                for n in SETS:
                    e = eff.get(n, 0.0) if v == NEW else 0.0
                    for i, im in enumerate(names[n]):
                        x = float(np.clip(base[n][i] + rng.normal(0, .02) + e + (eff.get(("seed", s), 0.0) if v == NEW else 0.0), 0, 1)); rows.append(dict(dataset=n, image=im, protocol="A", variant=v, seed=s, dice=x, dice_t45=x, dice_t50=x))
                df = pd.DataFrame(rows)
                if tamper and v == NEW and s == 5: df = tamper(df)
                df.to_csv(f"{d}/per_image.csv", index=False); json.dump(dict(ckpt_sha256={f"fold{k}": "a" * 64 for k in range(5)}), open(f"{d}/summary.json", "w"))
    good = {"ColonDB": .02, "ETIS": .02, "Kvasir120": 0.0, "ClinicDB612": 0.0}
    for name, eff, verdict in (("pass", good, "PASS"), ("no effect", {}, "FAIL"), ("one seed negative", {**good, ("seed", 5): -0.06}, "FAIL"), ("kvasir guard", dict(good, Kvasir120=-.03), "FAIL"), ("below +0.006", {"ColonDB": .004, "ETIS": .004}, "FAIL")):
        root = f"{tmp}/{name.replace(' ', '_')}"; make(root, eff); r = analyse(root); print(name, r["verdict"], r["mean_d"], r["n_positive"], r["sign_test_p_one_sided"]); assert r["verdict"] == verdict, (name, r["verdict"])
    assert sign_p(5) == 1 / 32 and sign_p(4) == 6 / 32
    for name, t in (("missing picture", lambda df: df.iloc[1:]), ("duplicate picture", lambda df: pd.concat([df, df.iloc[:1]])), ("NaN Dice", lambda df: df.assign(dice=[np.nan] + list(df.dice[1:]))),
                    ("renamed picture", lambda df: df.assign(image=["x"] + list(df.image[1:]))), ("wrong seed column", lambda df: df.assign(seed=9)), ("Dice above 1", lambda df: df.assign(dice=[1.5] + list(df.dice[1:])))):
        root = f"{tmp}/bad_{name.replace(' ', '_')}"; make(root, good, tamper=t)
        try: analyse(root); raise SystemExit(f"FAIL: damaged input '{name}' was accepted")
        except AssertionError as e: print("refused:", name, "->", str(e)[:70])
    print("selftest OK")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest()
    else: write(analyse(sys.argv[1]), sys.argv[2])
