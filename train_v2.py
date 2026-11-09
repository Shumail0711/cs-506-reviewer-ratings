"""
CS506 Midterm - music review rating prediction (macro F1).  v2

No boosting, no neural networks.

Stage "features" (slow, cached to disk):
  Level-1 models, all out-of-fold (OOF) so a row's feature never saw its own label:
    * Ridge on one-vs-rest class indicators, word 1-2gram TF-IDF of summary+review
      (-> class scores, expected score, cumulative ">= k" scores)
    * SGD logistic regression on the same TF-IDF
    * ComplementNB on the same TF-IDF
    * Ridge on summary-only word + char n-gram TF-IDF
    * "Joint" Ridge on TF-IDF + one-hot reviewer / album / artist
  Out-of-fold target encodings for reviewer / album / artist
    (mean score, count, residual vs text model, per-class rates)
  Reviewer time-neighbour features (score of the reviewer's previous / next labelled review, time gaps)
  Counts over all rows, vote / length / punctuation metadata.

Stage "model":
  Level-2 RandomForest + ExtraTrees (+ optional multinomial LogisticRegression) on the level-1 matrix,
  probabilities averaged, per-class multipliers tuned for macro F1 on OOB / CV predictions.

Modes:
  --mode val   : hold out 15% of labelled rows as pseudo test set and report macro F1 on them
  --mode final : train on all labelled rows, write submission.csv
"""
import argparse, time, os
import numpy as np, pandas as pd, scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, SGDClassifier, LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.metrics import classification_report

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--mode", default="val", choices=["val", "final"])
p.add_argument("--stage", default="all", choices=["features", "model", "all"])
p.add_argument("--n", type=int, default=0, help="subsample rows (debug)")
p.add_argument("--folds", type=int, default=5)
p.add_argument("--jobs", type=int, default=2, help="parallel folds for level-1 models")
p.add_argument("--cache", default="cache")
p.add_argument("--l2", default="rf,et,lr", help="level-2 models to blend: rf,et,lr")
p.add_argument("--trees", type=int, default=250)
p.add_argument("--joint", type=int, default=0, help="1 = also fit the (slow) joint text+id Ridge")
p.add_argument("--out", default="submission.csv")
args = p.parse_args()
SEED = 42
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

def macro_f1(y, pred, k=5):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    return float(np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-12)))

os.makedirs(args.cache, exist_ok=True)
tag = f"{args.mode}{'_n' + str(args.n) if args.n else ''}"
cache_file = os.path.join(args.cache, f"features_{tag}.npz")

# ===================================================================== FEATURES
def build_features():
    df = pd.read_csv(os.path.join(args.data, "train.csv"))
    if args.n:
        df = df.sample(args.n, random_state=SEED).sort_values("id").reset_index(drop=True)
    df["summary"] = df["summary"].fillna(""); df["reviewText"] = df["reviewText"].fillna("")
    N = len(df)
    labeled = df["Score"].notna().values
    y_all = df["Score"].fillna(1).astype(int).values - 1            # classes 0..4 (unlabelled rows unused)
    lab_idx = np.where(labeled)[0]; unl_idx = np.where(~labeled)[0]
    if args.mode == "val":
        tr_idx, ho_idx = train_test_split(lab_idx, test_size=0.15, random_state=SEED, stratify=y_all[lab_idx])
        ap_idx = np.concatenate([ho_idx, unl_idx])                  # holdout rows behave like test rows
    else:
        tr_idx, ho_idx, ap_idx = lab_idx, np.array([], int), unl_idx
    log("train rows", len(tr_idx), "apply rows", len(ap_idx), "(holdout", len(ho_idx), ")")

    # ---- text matrices (unsupervised transforms are fit on all rows, labels never used)
    text = (df["summary"] + " . " + df["summary"] + " . " + df["reviewText"].str.slice(0, 2500)).values
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2**19, alternate_sign=False, norm=None,
                           token_pattern=r"(?u)\b\w+\b|[!?]", dtype=np.float32)
    X = TfidfTransformer(sublinear_tf=True).fit_transform(hv.transform(text)).astype(np.float32).tocsr()
    sm = df["summary"].values
    hw = HashingVectorizer(ngram_range=(1, 2), n_features=2**18, alternate_sign=False, norm=None,
                           token_pattern=r"(?u)\b\w+\b|[!?]", dtype=np.float32)
    hc = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2**19, alternate_sign=False,
                           norm=None, dtype=np.float32)
    XS = sp.hstack([hw.transform(sm), hc.transform(sm)]).tocsr()
    XS = TfidfTransformer(sublinear_tf=True).fit_transform(XS).astype(np.float32).tocsr()
    XJ = None
    if args.joint:
        ids = df[["reviewerID", "album_mbid", "artist_mbid"]].fillna("NA").astype(str)
        oh = OneHotEncoder(handle_unknown="ignore", min_frequency=2, dtype=np.float32).fit_transform(ids)
        XJ = sp.hstack([X, oh]).tocsr()
    log("matrices", X.shape, XS.shape)

    skf = StratifiedKFold(args.folds, shuffle=True, random_state=SEED)
    folds = [(a, b) for a, b in skf.split(tr_idx, y_all[tr_idx])]   # positions inside tr_idx
    Y5 = np.eye(5, dtype=np.float32)[y_all]

    def _one(make, XX, Y, ra, rb, rap, kind):
        m = make(); m.fit(XX[ra], Y[ra])
        f = (lambda Z: m.predict(Z).reshape(Z.shape[0], -1)) if kind == "reg" else (lambda Z: m.predict_proba(Z))
        return f(XX[rb]), f(XX[rap])

    def oof(make, XX, Y, kind, name):
        res = Parallel(n_jobs=args.jobs)(delayed(_one)(make, XX, Y, tr_idx[a], tr_idx[b], ap_idx, kind) for a, b in folds)
        out_tr = np.zeros((len(tr_idx), res[0][0].shape[1]), np.float32); out_ap = np.zeros((len(ap_idx), res[0][0].shape[1]), np.float32)
        for (a, b), (pb, pa) in zip(folds, res):
            out_tr[b] = pb; out_ap += pa / len(folds)
        log(f"  {name} OOF macro F1 (argmax): {macro_f1(y_all[tr_idx], out_tr.argmax(1)):.4f}")
        return out_tr, out_ap

    feats_tr, feats_ap, names = [], [], []
    def add(ftr, fap, nm):
        feats_tr.append(np.asarray(ftr, np.float32)); feats_ap.append(np.asarray(fap, np.float32)); names.extend(nm)

    def ridge_block(XX, pre, alpha, iters):
        t, a = oof(lambda: Ridge(alpha=alpha, solver="sparse_cg", tol=1e-3, max_iter=iters), XX, Y5, "reg", pre)
        out = []
        for M in (t, a):
            k = np.arange(1, 6)
            out.append(np.column_stack([M, M @ k, 1 - M[:, 0], 1 - M[:, 0] - M[:, 1], M[:, 3] + M[:, 4]]))
        add(out[0], out[1], [f"{pre}{i}" for i in range(1, 6)] + [f"{pre}_score", f"{pre}_ge2", f"{pre}_ge3", f"{pre}_ge4"])
        return out[0][:, 5]                                          # OOF expected score for train rows

    log("Ridge text"); r_oof_score = ridge_block(X, "rt", 1.5, 40)
    log("Ridge summary-only"); ridge_block(XS, "rs", 1.0, 30)
    if args.joint:
        log("Ridge joint text+ids"); ridge_block(XJ, "rj", 1.5, 40)
    log("SGD logistic"); t, a = oof(lambda: SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=6, tol=None, random_state=SEED),
                                      X, y_all, "proba", "sgd"); add(t, a, [f"sgd{i}" for i in range(1, 6)])
    log("ComplementNB"); t, a = oof(lambda: ComplementNB(alpha=0.3), X, y_all, "proba", "cnb"); add(t, a, [f"cnb{i}" for i in range(1, 6)])

    # ---- target encodings (OOF), per-class rates, residual vs text model
    score = (y_all + 1).astype(float)
    prior = score[tr_idx].mean()
    prior_cls = np.bincount(y_all[tr_idx], minlength=5) / len(tr_idx)
    resid = np.zeros(N); resid[tr_idx] = score[tr_idx] - r_oof_score

    def encode(col, shrink):
        keys = pd.factorize(df[col].fillna("NA"))[0]; K = keys.max() + 1
        def stats(rows):
            kk = keys[rows]
            cnt = np.bincount(kk, minlength=K).astype(float)
            sc = np.bincount(kk, weights=score[rows], minlength=K)
            rs = np.bincount(kk, weights=resid[rows], minlength=K)
            cl = np.stack([np.bincount(kk, weights=(y_all[rows] == c).astype(float), minlength=K) for c in range(5)], 1)
            return cnt, sc, rs, cl
        def feats(st, rows, cscale):
            cnt, sc, rs, cl = st; kk = keys[rows]; c = cnt[kk]
            mean = (sc[kk] + shrink * prior) / (c + shrink)
            rmean = rs[kk] / (c + shrink)
            rates = (cl[kk] + shrink * prior_cls) / (c[:, None] + shrink)
            return np.column_stack([mean, c * cscale, rmean, rates])
        tr_out = np.zeros((len(tr_idx), 8), np.float32)
        for a, b in folds:
            tr_out[b] = feats(stats(tr_idx[a]), tr_idx[b], 1.0)
        ap_out = feats(stats(tr_idx), ap_idx, 1 - 1 / len(folds))      # scale count to match OOF
        return tr_out, ap_out
    for col, sh in [("reviewerID", 2.0), ("album_mbid", 5.0), ("artist_mbid", 5.0)]:
        t, a = encode(col, sh)
        add(t, a, [f"{col}_{s}" for s in ["mean", "n", "resid", "p1", "p2", "p3", "p4", "p5"]])
    log("target encodings done")

    # ---- reviewer time-neighbour features (labels only from known training rows, never the row itself)
    lab_val = np.full(N, np.nan); lab_val[tr_idx] = score[tr_idx]
    nb = pd.DataFrame({"rk": pd.factorize(df["reviewerID"])[0], "t": df["unixReviewTime"].values.astype(float),
                       "o": np.arange(N), "lab": lab_val})
    nb["lt"] = np.where(np.isnan(lab_val), np.nan, nb["t"])
    nb = nb.sort_values(["rk", "t", "o"])
    for nm, sh in (("prev", 1), ("next", -1)):
        for c in ("lab", "lt"):
            nb[f"{nm}_{c}"] = nb.groupby("rk", sort=False)[c].shift(sh)
            g = nb.groupby("rk", sort=False)[f"{nm}_{c}"]
            nb[f"{nm}_{c}"] = g.ffill() if sh == 1 else g.bfill()
    g = nb.groupby("rk", sort=False)["t"]
    nb["adj_prev"] = g.diff() / 86400; nb["adj_next"] = -g.diff(-1) / 86400
    nb["gap_prev"] = (nb["t"] - nb["prev_lt"]) / 86400; nb["gap_next"] = (nb["next_lt"] - nb["t"]) / 86400
    nb["nb_mean"] = nb[["prev_lab", "next_lab"]].mean(axis=1)
    nb = nb.sort_values("o")
    NB = nb[["prev_lab", "next_lab", "nb_mean", "gap_prev", "gap_next", "adj_prev", "adj_next"]].copy()
    NB[["prev_lab", "next_lab", "nb_mean"]] = NB[["prev_lab", "next_lab", "nb_mean"]].fillna(-1)
    NB[["gap_prev", "gap_next", "adj_prev", "adj_next"]] = NB[["gap_prev", "gap_next", "adj_prev", "adj_next"]].fillna(1e4)
    add(NB.values[tr_idx], NB.values[ap_idx], list(NB.columns))

    # ---- counts over ALL rows (unsupervised) + metadata
    cnts = pd.DataFrame({f"{c}_all": df.groupby(c)["id"].transform("size") for c in ["reviewerID", "album_mbid", "artist_mbid"]})
    rt, smm = df["reviewText"], df["summary"]
    meta = pd.DataFrame({
        "votes": df["TotalVotes"], "helpful": df["VotedHelpful"],
        "helpful_ratio": (df["VotedHelpful"] + 1) / (df["TotalVotes"] + 2),
        "year": df["unixReviewTime"] / 31556952 + 1970,
        "len_text": rt.str.len(), "len_sum": smm.str.len(), "words": rt.str.count(r"\w+"),
        "excl": rt.str.count("!"), "ques": rt.str.count(r"\?"), "sum_excl": smm.str.count("!"),
        "caps": rt.str.count(r"[A-Z]") / (rt.str.len() + 1),
        "n_genres": df["genres"].fillna("").str.count(",") + 1,
    })
    M = pd.concat([cnts, meta], axis=1)
    add(M.values[tr_idx], M.values[ap_idx], list(M.columns))

    Ztr = np.hstack(feats_tr); Zap = np.hstack(feats_ap)
    log("level-1 matrix", Ztr.shape)
    np.savez_compressed(cache_file, Ztr=Ztr, Zap=Zap, names=np.array(names), ytr=y_all[tr_idx],
                        ap_ids=df["id"].values[ap_idx], n_ho=len(ho_idx), yho=y_all[ho_idx])

# ===================================================================== LEVEL 2
def tune_weights(P, y, iters=3):
    w = np.ones(P.shape[1]); grid = np.exp(np.linspace(-1.0, 1.0, 41))
    best = macro_f1(y, (P * w).argmax(1))
    for _ in range(iters):
        for c in range(P.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[c] = g
                s = macro_f1(y, (P * w2).argmax(1))
                if s > best: best, w = s, w2
    return w, best

def level2():
    z = np.load(cache_file, allow_pickle=True)
    Ztr, Zap, names, ytr = z["Ztr"], z["Zap"], list(z["names"]), z["ytr"]
    n_ho = int(z["n_ho"]); yho = z["yho"]
    log("level-2 on", Ztr.shape, "models:", args.l2)
    oobs, aps, imp = {}, {}, None
    if "rf" in args.l2:
        rf = RandomForestClassifier(n_estimators=args.trees, min_samples_leaf=12, max_features=0.35, max_samples=0.5,
                                    class_weight="balanced_subsample", oob_score=True, n_jobs=-1, random_state=SEED).fit(Ztr, ytr)
        oobs["rf"] = np.nan_to_num(rf.oob_decision_function_, nan=0.2); aps["rf"] = rf.predict_proba(Zap)
        imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
        log(f"  RF  OOB macro F1 {macro_f1(ytr, oobs['rf'].argmax(1)):.4f}")
    if "et" in args.l2:
        et = ExtraTreesClassifier(n_estimators=args.trees, min_samples_leaf=8, max_features=0.5, max_samples=0.5, bootstrap=True,
                                  class_weight="balanced_subsample", oob_score=True, n_jobs=-1, random_state=SEED).fit(Ztr, ytr)
        oobs["et"] = np.nan_to_num(et.oob_decision_function_, nan=0.2); aps["et"] = et.predict_proba(Zap)
        log(f"  ET  OOB macro F1 {macro_f1(ytr, oobs['et'].argmax(1)):.4f}")
    if "lr" in args.l2:
        sc = StandardScaler().fit(Ztr)
        lr = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced")
        oobs["lr"] = cross_val_predict(lr, sc.transform(Ztr), ytr, cv=3, method="predict_proba", n_jobs=1)
        aps["lr"] = lr.fit(sc.transform(Ztr), ytr).predict_proba(sc.transform(Zap))
        log(f"  LR  CV  macro F1 {macro_f1(ytr, oobs['lr'].argmax(1)):.4f}")
    P_oob = np.mean([oobs[k] for k in oobs], 0); P_ap = np.mean([aps[k] for k in aps], 0)
    log(f"  BLEND OOB macro F1 {macro_f1(ytr, P_oob.argmax(1)):.4f}")
    w, best = tune_weights(P_oob, ytr)
    log("  tuned class weights", np.round(w, 2), "-> OOB macro F1", round(best, 4))
    pred = (P_ap * w).argmax(1)

    if args.mode == "val":
        print("\n=== HOLDOUT (acts like the leaderboard) ===")
        for k in aps: print(f"  {k:4s} raw macro F1: {macro_f1(yho, aps[k][:n_ho].argmax(1)):.4f}")
        print(f"  blend raw   : {macro_f1(yho, P_ap[:n_ho].argmax(1)):.4f}")
        print(f"  blend tuned : {macro_f1(yho, pred[:n_ho]):.4f}")
        print(classification_report(yho + 1, pred[:n_ho] + 1, zero_division=0))
        if imp is not None: print(imp.head(20))
    else:
        ss = pd.read_csv(os.path.join(args.data, "sample_submission.csv"))
        ss["Score"] = ss["id"].map(dict(zip(z["ap_ids"], pred + 1))).astype(int)
        ss.to_csv(args.out, index=False)
        log("wrote", args.out, ss["Score"].value_counts(normalize=True).sort_index().round(3).to_dict())

if args.stage in ("features", "all"):
    build_features()
if args.stage in ("model", "all"):
    level2()
