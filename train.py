"""
CS506 Midterm - music review rating prediction (macro F1).

Pipeline (no boosting, no neural nets):
  1. Text -> hashed word 1-2gram TF-IDF
  2. Level-1 text models, out-of-fold (OOF): Ridge regression, LinearSVC, ComplementNB
  3. Out-of-fold target encodings: reviewer / album / artist (raw score + residual of text model)
  4. Level-2 RandomForest on [level-1 outputs + encodings + metadata features]
  5. Tune per-class probability multipliers to maximise macro F1 (on OOB predictions)

Modes:
  --mode val   : hold out 15% of labelled rows as a pseudo-test set, report macro F1 on it
  --mode final : train on all labelled rows, write submission.csv
"""
import argparse, time, os
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, classification_report

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--mode", default="val", choices=["val", "final"])
p.add_argument("--n", type=int, default=0, help="subsample rows (debug)")
p.add_argument("--folds", type=int, default=5)
p.add_argument("--out", default="submission.csv")
args = p.parse_args()
SEED = 42
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ load
df = pd.read_csv(os.path.join(args.data, "train.csv"))
if args.n:
    df = df.sample(args.n, random_state=SEED).sort_values("id").reset_index(drop=True)
df["summary"] = df["summary"].fillna(""); df["reviewText"] = df["reviewText"].fillna("")
labeled = df["Score"].notna().values
y_all = df["Score"].fillna(0).astype(int).values - 1          # classes 0..4
lab_idx = np.where(labeled)[0]; unl_idx = np.where(~labeled)[0]

if args.mode == "val":
    tr_idx, ho_idx = train_test_split(lab_idx, test_size=0.15, random_state=SEED, stratify=y_all[lab_idx])
    ap_idx = np.concatenate([ho_idx, unl_idx])   # rows we "predict" (holdout behaves like test)
else:
    tr_idx, ap_idx = lab_idx, unl_idx
log("train rows", len(tr_idx), "apply rows", len(ap_idx))

# ------------------------------------------------------------------ text features
text = (df["summary"] + " . " + df["summary"] + " . " + df["reviewText"].str.slice(0, 2500)).values
hv = HashingVectorizer(ngram_range=(1, 2), n_features=2**19, alternate_sign=False, norm=None,
                       token_pattern=r"(?u)\b\w+\b|[!?]", dtype=np.float32)
X = hv.transform(text)
X = TfidfTransformer(sublinear_tf=True).fit_transform(X).astype(np.float32).tocsr()   # unsupervised -> fit on all rows
log("tfidf", X.shape, "nnz", X.nnz)

skf = StratifiedKFold(args.folds, shuffle=True, random_state=SEED)
folds = [(a, b) for a, b in skf.split(tr_idx, y_all[tr_idx])]   # positions inside tr_idx

def oof_model(make, kind):
    """Return OOF predictions for tr_idx and fold-averaged predictions for ap_idx."""
    out_tr = out_ap = None
    for k, (a, b) in enumerate(folds):
        m = make()
        if kind == "multi":
            Y = np.eye(5, dtype=np.float32)[y_all[tr_idx[a]]]                     # one-hot class indicators
            m.fit(X[tr_idx[a]], Y)
        else:
            m.fit(X[tr_idx[a]], y_all[tr_idx[a]])
        f = (lambda Z: m.predict(Z).reshape(len(Z) if isinstance(Z, np.ndarray) else Z.shape[0], -1)) if kind in ("reg", "multi") else \
            (lambda Z: m.predict_proba(Z))
        pb, pa = f(X[tr_idx[b]]), f(X[ap_idx])
        if out_tr is None:
            out_tr = np.zeros((len(tr_idx), pb.shape[1]), np.float32); out_ap = np.zeros((len(ap_idx), pb.shape[1]), np.float32)
        out_tr[b] = pb; out_ap += pa / len(folds)
        log(f"  fold {k+1}/{len(folds)} done")
    return out_tr, out_ap

feats_tr, feats_ap, names = [], [], []
def add(ftr, fap, nm):
    feats_tr.append(ftr); feats_ap.append(fap); names.extend(nm)

log("Ridge (expected score)")
r_tr, r_ap = oof_model(lambda: Ridge(alpha=1.5, solver="sparse_cg", tol=1e-3, max_iter=60), "reg")
add(r_tr, r_ap, ["ridge"])
log("Ridge one-vs-rest class indicators")
s_tr, s_ap = oof_model(lambda: Ridge(alpha=1.5, solver="sparse_cg", tol=1e-3, max_iter=40), "multi")
add(s_tr, s_ap, [f"svc{i}" for i in range(1, 6)])
log("ComplementNB")
n_tr, n_ap = oof_model(lambda: ComplementNB(alpha=0.3), "proba")
add(n_tr, n_ap, [f"cnb{i}" for i in range(1, 6)])
log("text-model OOF macro F1 (ridge-indicator argmax):", f1_score(y_all[tr_idx], s_tr.argmax(1), average="macro"))

# ------------------------------------------------------------------ target encodings (OOF)
score = (y_all + 1).astype(float)
prior = score[tr_idx].mean()
resid = np.full(len(df), np.nan); resid[tr_idx] = score[tr_idx] - r_tr[:, 0]   # score minus what the text alone explains

def target_encode(col, val, shrink, prior_val):
    keys = pd.factorize(df[col])[0]; K = keys.max() + 1
    def stats(fit_rows):
        s = np.bincount(keys[fit_rows], weights=val[fit_rows], minlength=K)
        c = np.bincount(keys[fit_rows], minlength=K).astype(float)
        return (s + shrink * prior_val) / (c + shrink), c
    tr_out = np.zeros((len(tr_idx), 2), np.float32)
    for a, b in folds:
        m, c = stats(tr_idx[a]); kb = keys[tr_idx[b]]; tr_out[b, 0] = m[kb]; tr_out[b, 1] = c[kb]
    m, c = stats(tr_idx); ka = keys[ap_idx]
    ap_out = np.stack([m[ka], c[ka] * (1 - 1 / len(folds))], 1).astype(np.float32)   # scale count to match OOF
    return tr_out, ap_out

for col, sh in [("reviewerID", 2.0), ("album_mbid", 5.0), ("artist_mbid", 5.0)]:
    a, b = target_encode(col, score, sh, prior);  add(a, b, [f"{col}_mean", f"{col}_n"])
    a, b = target_encode(col, resid, sh, 0.0);    add(a[:, :1], b[:, :1], [f"{col}_resid"])
log("target encodings done")

# ------------------------------------------------------------------ metadata features
def meta(d):
    rt, sm = d["reviewText"], d["summary"]
    f = pd.DataFrame({
        "votes": d["TotalVotes"], "helpful": d["VotedHelpful"],
        "helpful_ratio": (d["VotedHelpful"] + 1) / (d["TotalVotes"] + 2),
        "year": d["unixReviewTime"] / 31556952 + 1970,
        "len_text": rt.str.len(), "len_sum": sm.str.len(), "words": rt.str.count(r"\w+"),
        "excl": rt.str.count("!"), "ques": rt.str.count(r"\?"),
        "caps": rt.str.count(r"[A-Z]") / (rt.str.len() + 1),
        "n_genres": d["genres"].fillna("").str.count(",") + 1,
    })
    return f.values.astype(np.float32), list(f.columns)
M, mnames = meta(df)
add(M[tr_idx], M[ap_idx], mnames)

Ztr = np.hstack(feats_tr); Zap = np.hstack(feats_ap)
log("level-2 matrix", Ztr.shape)

# ------------------------------------------------------------------ level-2 model
rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=25, max_features=0.4, max_samples=0.35,
                            class_weight="balanced_subsample", oob_score=True, n_jobs=-1, random_state=SEED)
rf.fit(Ztr, y_all[tr_idx])
oob = rf.oob_decision_function_; oob = np.nan_to_num(oob, nan=0.2)
log("RF OOB macro F1 (raw argmax):", f1_score(y_all[tr_idx], oob.argmax(1), average="macro"))

# ------------------------------------------------------------------ tune class multipliers for macro F1
def tune_weights(P, y, iters=3):
    w = np.ones(P.shape[1]); grid = np.exp(np.linspace(-1.0, 1.0, 21))
    best = f1_score(y, (P * w).argmax(1), average="macro")
    for _ in range(iters):
        for c in range(P.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[c] = g
                s = f1_score(y, (P * w2).argmax(1), average="macro")
                if s > best: best, w = s, w2
    return w, best
w, best = tune_weights(oob, y_all[tr_idx])
log("tuned class weights", np.round(w, 2), "-> OOB macro F1", round(best, 4))

Pap = rf.predict_proba(Zap)
pred_ap = (Pap * w).argmax(1) + 1

if args.mode == "val":
    n_ho = len(ho_idx)
    yh = y_all[ho_idx] + 1
    print("\n=== HOLDOUT (acts like the leaderboard) ===")
    print("raw   macro F1:", round(f1_score(yh, Pap[:n_ho].argmax(1) + 1, average="macro"), 4))
    print("tuned macro F1:", round(f1_score(yh, pred_ap[:n_ho], average="macro"), 4))
    print(classification_report(yh, pred_ap[:n_ho], zero_division=0))
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    print(imp.head(15))
else:
    ss = pd.read_csv(os.path.join(args.data, "sample_submission.csv"))
    id2pred = dict(zip(df["id"].values[ap_idx], pred_ap))
    ss["Score"] = ss["id"].map(id2pred).astype(int)
    ss.to_csv(args.out, index=False)
    log("wrote", args.out, ss["Score"].value_counts(normalize=True).sort_index().round(3).to_dict())
