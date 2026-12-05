"""FROZEN PolypGen external-replication analysis (rule PG-1, written 2026-12-03 BEFORE any seed 3-7 result was seen; text in CLAIMS.md "FROZEN PG-1").
Input : a folder that holds eval_x/polypgen/A_base_s{3..7}/per_image.csv and eval_x/polypgen/A_base_zoom_black_s{3..7}/per_image.csv
        (made by evaluate_extra.py --exp polypgen with the default --pg_configs raw; ground truth at ORIGINAL resolution)
Output: pg1_result.json + pg1_result.md (the decision label and every number behind it)
python polypgen_primary_analysis.py <folder_with_polypgen_dirs> <out_dir>      |      python polypgen_primary_analysis.py --selftest

RULE PG-1 (nothing below may be changed after the first confirmation result is opened)
 Frames   : primary Dice frames = stratum single_valid (1,411 frames, 6 centres) and seq_valid (1,710 frames; the 21 sequences that have at least one such frame).
            NOT in the primary endpoint: single_emptymask (125), seq_annot_neg (515), single_nomask (1), neg (4,275 dedicated polyp-free frames): reported separately.
 Model    : configuration 'raw' only (5-fold ensemble x 4 flips, OOF threshold of that model), Dice at the original resolution.
 Endpoint : E(method, seed) = 0.5 * E_single + 0.5 * E_seq ; E_single = mean over the 6 centres of the centre's mean Dice over its single_valid frames ;
            E_seq = mean over the 21 sequences of the sequence's mean Dice over its seq_valid frames.   d_s = E(base_zoom_black, s) - E(base, s), seeds s = 3..7.
 Minimum effect: +0.005 Dice.
 Guardrail G1 (false alarms): on the 4,275 dedicated polyp-free frames, a frame is a false alarm if ANY pixel is predicted; rate per negative sequence, mean over the 23 negative
            sequences, mean over seeds; base_zoom_black minus base must be <= +0.03 (3 percentage points).
 Guardrail G2 (centres): for each of the 6 centres, seed-averaged mean Dice of base_zoom_black minus base must be >= -0.02.
 Uncertainty: seed-averaged frame-paired differences; 5,000 cluster bootstrap draws (seed 12345): single frames resampled with replacement inside each centre, sequences resampled
            with replacement as whole clusters; the 95% interval is the 2.5 and 97.5 percentiles of the resulting difference of E.
 Decision : REPLICATED      = mean d_s >= +0.005 AND d_s > 0 for at least 4 of the 5 seeds AND bootstrap lower bound > 0 AND G1 AND G2.
            INCONCLUSIVE   = G1 and G2 hold and mean d_s >= +0.005 but the seed or bootstrap condition fails.
            NOT REPLICATED = everything else (mean d_s < +0.005, or a guardrail fails).
 Secondary (reported, never decisive): the same E at the fixed thresholds .45 and .50 (dice_t45 / dice_t50), E after shrinking the binary masks to 768 px (dice_binmask_shrunk768; a mask-downsampling sensitivity, not the old inference pipeline), frame-pooled single-frame Dice,
            false-alarm rates of seq_annot_neg and single_emptymask frames, per-centre table, all d_s."""
import json, os, sys
import numpy as np, pandas as pd

SEEDS = [3, 4, 5, 6, 7]; BASE, NEW = "base", "base_zoom_black"
MIN_EFFECT, FA_MARGIN, CENTRE_MARGIN, N_BOOT, BOOT_SEED = 0.005, 0.03, 0.02, 5000, 12345
N_CENTRES, N_SEQ_VALID, N_NEG_SEQ = 6, 21, 23


def validate(d, tag):
    """INPUT VALIDATION (amendment 1, 2026-12-05): the rule is only computed on the COMPLETE frozen population; nothing is silently dropped or averaged over missing values."""
    import polypgen as pg
    assert d.index.is_unique, f"{tag}: duplicate frames"
    assert len(d) == sum(pg.EXPECTED_STRATA.values()), f"{tag}: {len(d)} frames, expected {sum(pg.EXPECTED_STRATA.values())}"
    assert d["stratum"].value_counts().to_dict() == pg.EXPECTED_STRATA, f"{tag}: stratum counts differ from the frozen release"
    assert pg.frames_sha256(zip(d.index.astype(str), d["stratum"], d["dataset"].astype(str))) == pg.EXPECTED_FRAMES_SHA256, f"{tag}: frame identities / centres / sequences differ from the frozen release"
    pos = d["stratum"].isin(["single_valid", "seq_valid"])
    for c in ("dice", "dice_t45", "dice_t50"):
        x = pd.to_numeric(d.loc[pos, c], errors="coerce"); assert np.isfinite(x).all() and x.between(0, 1).all(), f"{tag}: primary metric {c} not finite in [0,1]"
    x = pd.to_numeric(d.loc[~pos, "pred_any"], errors="coerce"); assert x.isin([0, 1]).all(), f"{tag}: pred_any not 0/1 on frames without a polyp"
    return d


def load(folder, method, seed):
    f = os.path.join(folder, f"A_{method}_s{seed}", "per_image.csv")
    d = pd.read_csv(f)
    assert (d.protocol == "A").all() and (d.variant == method).all() and (d.seed == seed).all(), f"{f}: protocol / variant / seed differ from the request"
    d = d[d.config == "raw"].set_index("image")
    return validate(d, f"{method} seed {seed}")


def endpoint(d, col="dice"):
    """returns E, E_single, E_seq and the per-centre means"""
    s = d[d.stratum == "single_valid"]; q = d[d.stratum == "seq_valid"]
    cen = s.groupby("dataset")[col].mean(); seq = q.groupby("dataset")[col].mean()
    assert len(cen) == N_CENTRES and len(seq) == N_SEQ_VALID, (len(cen), len(seq))
    return 0.5 * cen.mean() + 0.5 * seq.mean(), cen.mean(), seq.mean(), cen


def fa_rate(d):
    z = d[d.stratum == "neg"]; r = z.groupby("dataset")["pred_any"].mean()
    assert len(r) == N_NEG_SEQ, len(r); return float(r.mean())


def analyse(folder):
    R = {m: {s: load(folder, m, s) for s in SEEDS} for m in (BASE, NEW)}
    ref = R[BASE][SEEDS[0]]
    for m in R:
        for s in SEEDS:
            x = R[m][s]; assert x.index.equals(ref.index) and (x["stratum"].values == ref["stratum"].values).all() and (x["dataset"].values == ref["dataset"].values).all(), f"{m} seed {s}: frames / strata / centres differ from the other models"
    res = dict(rule="PG-1", seeds=SEEDS)
    E = {m: {s: endpoint(R[m][s]) for s in SEEDS} for m in (BASE, NEW)}
    d_s = {s: E[NEW][s][0] - E[BASE][s][0] for s in SEEDS}
    res["E"] = {m: {s: round(E[m][s][0], 5) for s in SEEDS} for m in E}; res["d_s"] = {s: round(v, 5) for s, v in d_s.items()}
    mean_d = float(np.mean(list(d_s.values()))); n_pos = int(sum(v > 0 for v in d_s.values())); res.update(mean_d=round(mean_d, 5), n_positive_seeds=n_pos)
    # guardrails
    g1 = float(np.mean([fa_rate(R[NEW][s]) - fa_rate(R[BASE][s]) for s in SEEDS]))
    cen = {m: pd.concat([E[m][s][3] for s in SEEDS], axis=1).mean(1) for m in E}; g2 = (cen[NEW] - cen[BASE])
    res.update(G1_false_alarm_diff=round(g1, 5), G1_pass=bool(g1 <= FA_MARGIN), G2_centre_diff={k: round(float(v), 5) for k, v in g2.items()}, G2_pass=bool((g2 >= -CENTRE_MARGIN).all()))
    # cluster bootstrap on seed-averaged frame-paired differences
    avg = lambda m: pd.concat([R[m][s]["dice"] for s in SEEDS], axis=1).mean(1)
    a, b = avg(NEW), avg(BASE); df = pd.DataFrame(dict(diff=a - b, stratum=R[BASE][SEEDS[0]].stratum, ds=R[BASE][SEEDS[0]].dataset))
    sing = {c: g["diff"].dropna().values for c, g in df[df.stratum == "single_valid"].groupby("ds")}
    seqd = df[df.stratum == "seq_valid"].groupby("ds")["diff"].mean().values
    rng = np.random.default_rng(BOOT_SEED); out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        e1 = np.mean([rng.choice(v, len(v)).mean() for v in sing.values()]); e2 = rng.choice(seqd, len(seqd)).mean(); out[i] = 0.5 * e1 + 0.5 * e2
    lo, hi = np.percentile(out, [2.5, 97.5]); res.update(boot_lo=round(float(lo), 5), boot_hi=round(float(hi), 5), boot_point=round(float(0.5 * np.mean([v.mean() for v in sing.values()]) + 0.5 * seqd.mean()), 5))
    ok_effect = mean_d >= MIN_EFFECT; ok_seed = n_pos >= 4; ok_boot = lo > 0; ok_guard = res["G1_pass"] and res["G2_pass"]
    res["label"] = "REPLICATED" if (ok_effect and ok_seed and ok_boot and ok_guard) else ("INCONCLUSIVE" if (ok_guard and ok_effect) else "NOT REPLICATED")
    # secondary (descriptive)
    sec = {}
    for col in ("dice_t45", "dice_t50", "dice_binmask_shrunk768"):
        try: sec[col + "_mean_d"] = round(float(np.mean([endpoint(R[NEW][s], col)[0] - endpoint(R[BASE][s], col)[0] for s in SEEDS])), 5)
        except Exception as ex: sec[col + "_mean_d"] = f"n/a ({type(ex).__name__})"
    sec["single_frame_pooled_mean_d"] = round(float(np.mean([R[NEW][s][R[NEW][s].stratum == "single_valid"].dice.mean() - R[BASE][s][R[BASE][s].stratum == "single_valid"].dice.mean() for s in SEEDS])), 5)
    for st in ("seq_annot_neg", "single_emptymask"):
        f = lambda m: float(np.mean([R[m][s][R[m][s].stratum == st].pred_any.mean() for s in SEEDS])); sec[f"false_alarm_{st}"] = dict(base=round(f(BASE), 4), new=round(f(NEW), 4))
    res["secondary"] = sec
    return res


def write(res, out):
    os.makedirs(out, exist_ok=True); json.dump(res, open(os.path.join(out, "pg1_result.json"), "w"), indent=1)
    L = [f"# PG-1 result: **{res['label']}**", "", f"mean d_s = {res['mean_d']:+.4f} (min effect +{MIN_EFFECT}); positive seeds {res['n_positive_seeds']}/5; bootstrap 95% interval [{res['boot_lo']:+.4f}, {res['boot_hi']:+.4f}] (point {res['boot_point']:+.4f})",
         f"G1 false-alarm difference {res['G1_false_alarm_diff']:+.4f} (limit +{FA_MARGIN}) -> {'pass' if res['G1_pass'] else 'FAIL'}; G2 centres -> {'pass' if res['G2_pass'] else 'FAIL'}: {res['G2_centre_diff']}",
         "", "| seed | E base | E base_zoom_black | d_s |", "|---|---|---|---|"] + [f"| {s} | {res['E'][BASE][s]:.4f} | {res['E'][NEW][s]:.4f} | {res['d_s'][s]:+.4f} |" for s in SEEDS] + ["", "Secondary (descriptive): " + json.dumps(res["secondary"])]
    open(os.path.join(out, "pg1_result.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def fake_frames():
    """a fake population with EXACTLY the frozen stratum counts, 6 centres, 21 valid sequences + 2 fully empty ones, 23 negative sequences"""
    import polypgen as pg
    E = pg.EXPECTED_STRATA; rows = []
    rows += [("single_valid", f"C{1 + i % 6}", f"C{1 + i % 6}/f{i}") for i in range(E["single_valid"])]
    rows += [("seq_valid", f"seq{3 + i % 21}", f"seq{3 + i % 21}/f{i}") for i in range(E["seq_valid"])]
    rows += [("seq_annot_neg", f"seq{1 if i % 2 else 7}", f"seq{1 if i % 2 else 7}/e{i}") for i in range(E["seq_annot_neg"])]
    rows += [("single_emptymask", f"C{1 + i % 6}", f"C{1 + i % 6}/m{i}") for i in range(E["single_emptymask"])]
    rows += [("single_nomask", "C3", "C3/nomask0")]
    rows += [("neg", f"seq{1 + i % 23}_neg", f"seq{1 + i % 23}_neg/n{i}") for i in range(E["neg"])]
    return rows


def selftest():
    import tempfile, polypgen as pg
    rng = np.random.default_rng(0); tmp = tempfile.mkdtemp(); fr = fake_frames(); pg.EXPECTED_FRAMES_SHA256 = pg.frames_sha256((n, st, g) for st, g, n in fr)   # the fake population is "the frozen release" for this test
    base_dice = {n: rng.uniform(.3, .9) for st, g, n in fr}

    def make(root, effect, fa_shift, tamper=None):
        for m in (BASE, NEW):
            for s in SEEDS:
                os.makedirs(f"{root}/A_{m}_s{s}", exist_ok=True); rows = []
                for st, g, n in fr:
                    dv = float(np.clip(base_dice[n] + rng.normal(0, .03) + (effect if m == NEW else 0), 0, 1)) if st.endswith("_valid") else np.nan
                    pa = float(rng.random() < (0.5 + (fa_shift if m == NEW else 0)))
                    rows.append(dict(protocol="A", variant=m, seed=s, config="raw", stratum=st, dataset=g, image=n, dice=dv, pred_any=pa, dice_t45=dv, dice_t50=dv, dice_binmask_shrunk768=dv))
                df = pd.DataFrame(rows)
                if tamper and m == NEW and s == 5: df = tamper(df)
                df.to_csv(f"{root}/A_{m}_s{s}/per_image.csv", index=False)
    for effect, fa_shift, label in ((0.02, 0.0, "REPLICATED"), (0.0, 0.0, "NOT REPLICATED"), (0.02, 0.2, "NOT REPLICATED")):
        root = f"{tmp}/{effect}_{fa_shift}"; make(root, effect, fa_shift)
        r = analyse(root); print(effect, fa_shift, r["label"], r["mean_d"], r["boot_lo"], r["G1_false_alarm_diff"]); assert r["label"] == label, (r["label"], label)
    # completeness: every kind of damaged input must be REFUSED, never turned into a label
    def nan_dice(df): df.loc[df.index[0], "dice"] = np.nan; return df
    def dup(df): return pd.concat([df, df.iloc[:1]])
    def restratum(df): df.loc[df.stratum == "single_valid", "stratum"] = "seq_valid"; return df.assign(stratum=df.stratum)
    def swap_row(df): df = df.copy(); df.loc[0, "image"] = "C9/not_a_frame"; return df
    for name, t in (("truncated to 50 rows", lambda df: df.groupby("stratum").head(2).head(50)), ("one frame missing", lambda df: df.iloc[1:]), ("duplicate frame", dup),
                    ("changed stratum", restratum), ("NaN primary Dice", nan_dice), ("foreign frame", swap_row)):
        root = f"{tmp}/bad_{name.replace(' ', '_')}"; make(root, 0.02, 0.0, tamper=t)
        try: analyse(root); raise SystemExit(f"FAIL: damaged input '{name}' was accepted")
        except AssertionError as e: print("refused:", name, "->", str(e)[:70])
    print("selftest OK")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest()
    else: write(analyse(sys.argv[1]), sys.argv[2])
