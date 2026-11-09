"""
CS506 Midterm - music review rating prediction (macro F1).  v4

No boosting, no neural networks.

Level 1 (all out-of-fold, so a row's features never see its own label; each block is cached in cache/):
  Text representations (unsupervised, fit on all rows):
    X   : word 1-2gram TF-IDF of summary x2 + first 2500 chars of review
    XS  : summary-only word 1-2gram + char 2-5gram TF-IDF
    X3  : word 1-3gram TF-IDF of summary x2 + FULL review, larger hash space (2^21)
  Text models:
    rt   Ridge (X)                    rs   Ridge (XS)
    sgd  SGD logistic (X)             sgdb SGD logistic, stronger reg (X)
    mh   SGD modified-huber (X)       sgds SGD logistic (XS)
    cnb  ComplementNB (X)             cnbs ComplementNB (XS)
    nbs  NB-weighted logistic, one-vs-rest (NBSVM-style, Wang & Manning 2012) (X)
    ord  ordinal SGD binaries P(y>=2..5) (X)
    s3   SGD logistic (X3)            o3   ordinal SGD binaries (X3)
  Target encodings (reviewer / album / artist), reviewer time-neighbour labels, counts, metadata.

Level 2: RandomForest + ExtraTrees + LogisticRegression blend, per-class multipliers tuned for macro F1.

Modes:
  --mode val   : hold out 15% of labelled rows as pseudo test set and report macro F1 on them
  --mode final : train on all labelled rows, write the submission
"""
import argparse, time, os, gc
import numpy as np, pandas as pd, scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, SGDClassifier, LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.metrics import classification_report

ALL_BLOCKS = "rt,rs,sgd,sgdb,mh,sgds,cnb,cnbs,nbs,ord"   # s3,o3 (word 1-3gram, full text) need >6 GB RAM: off by default
p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--mode", default="val", choices=["val", "final"])
p.add_argument("--blocks", default=ALL_BLOCKS, help="comma list of level-1 text blocks to use")
p.add_argument("--folds", type=int, default=5)
p.add_argument("--jobs", type=int, default=2, help="parallel folds for level-1 models")
p.add_argument("--cache", default="cache")
p.add_argument("--l2", default="rf,et,lr", help="level-2 models to blend: rf,et,lr")
p.add_argument("--trees", type=int, default=250)
p.add_argument("--n", type=int, default=0, help="subsample rows (debug)")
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
blocks = [b for b in args.blocks.split(",") if b]

# ===================================================================== DATA + SPLIT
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
skf = StratifiedKFold(args.folds, shuffle=True, random_state=SEED)
folds = [(a, b) for a, b in skf.split(tr_idx, y_all[tr_idx])]   # positions inside tr_idx
Y5 = np.eye(5, dtype=np.float32)[y_all]
KS = np.arange(1, 6)

# ===================================================================== TEXT MATRICES (built lazily)
_mats = {}
TOK = r"(?u)\b\w+\b|[!?]"
def mat(name):
    if name in _mats: return _mats[name]
    tfidf = lambda M: TfidfTransformer(sublinear_tf=True).fit_transform(M).astype(np.float32).tocsr()
    if name == "X":
        text = (df["summary"] + " . " + df["summary"] + " . " + df["reviewText"].str.slice(0, 2500)).values
        M = tfidf(HashingVectorizer(ngram_range=(1, 2), n_features=2**19, alternate_sign=False, norm=None,
                                    token_pattern=TOK, dtype=np.float32).transform(text))
    elif name == "XS":
        sm = df["summary"].values
        hw = HashingVectorizer(ngram_range=(1, 2), n_features=2**18, alternate_sign=False, norm=None, token_pattern=TOK, dtype=np.float32)
        hc = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2**19, alternate_sign=False, norm=None, dtype=np.float32)
        M = tfidf(sp.hstack([hw.transform(sm), hc.transform(sm)]).tocsr())
    elif name == "X3":
        text = (df["summary"] + " . " + df["summary"] + " . " + df["reviewText"]).values
        M = tfidf(HashingVectorizer(ngram_range=(1, 3), n_features=2**21, alternate_sign=False, norm=None,
                                    token_pattern=TOK, dtype=np.float32).transform(text))
    _mats[name] = M
    log(f"built matrix {name} {M.shape} nnz={M.nnz:,}")
    return M

# ===================================================================== LEVEL-1 FOLD FUNCTIONS
# each returns (predictions for the held-out fold rows, predictions for the apply rows)
def fit_reg(XX, ra, rb, rap, alpha, iters):
    m = Ridge(alpha=alpha, solver="sparse_cg", tol=1e-3, max_iter=iters).fit(XX[ra], Y5[ra])
    return m.predict(XX[rb]), m.predict(XX[rap])

def fit_proba(XX, ra, rb, rap, make):
    m = make().fit(XX[ra], y_all[ra])
    return m.predict_proba(XX[rb]), m.predict_proba(XX[rap])

def fit_nbsvm(XX, ra, rb, rap, alpha):
    Xa, Xb, Xp = XX[ra], XX[rb], XX[rap]; ya = y_all[ra]
    ob, op = [], []
    for c in range(5):
        pos = ya == c
        pc = np.asarray(Xa[pos].sum(0)).ravel() + 1.0; qc = np.asarray(Xa[~pos].sum(0)).ravel() + 1.0
        R = sp.diags(np.log((pc / pc.sum()) / (qc / qc.sum())).astype(np.float32))   # NB log-count ratio
        m = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=8, tol=None, random_state=SEED).fit(Xa @ R, pos)
        ob.append(m.predict_proba(Xb @ R)[:, 1]); op.append(m.predict_proba(Xp @ R)[:, 1])
    return np.column_stack(ob), np.column_stack(op)

def fit_ordinal(XX, ra, rb, rap, alpha):
    Xa, Xb, Xp = XX[ra], XX[rb], XX[rap]; ya = y_all[ra]
    ob, op = [], []
    for k in range(1, 5):                                        # P(class >= k), classes 0..4  ->  stars >= 2..5
        m = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=8, tol=None, random_state=SEED).fit(Xa, ya >= k)
        ob.append(m.predict_proba(Xb)[:, 1]); op.append(m.predict_proba(Xp)[:, 1])
    return np.column_stack(ob), np.column_stack(op)

def sgd(alpha, loss="log_loss"):
    return lambda: SGDClassifier(loss=loss, alpha=alpha, max_iter=8, tol=None, random_state=SEED)

# block name -> (matrix, fold function, kwargs, post-processing)
def ridge_post(M): return np.column_stack([M, M @ KS, 1 - M[:, 0], 1 - M[:, 0] - M[:, 1], M[:, 3] + M[:, 4]])
def proba_post(M): return np.column_stack([M, M @ KS])
def ident(M): return M
BLOCKS = {
    "rt":   ("X",  fit_reg,     dict(alpha=1.5, iters=40),          ridge_post),
    "rs":   ("XS", fit_reg,     dict(alpha=1.0, iters=30),          ridge_post),
    "sgd":  ("X",  fit_proba,   dict(make=sgd(2e-6)),               proba_post),
    "sgdb": ("X",  fit_proba,   dict(make=sgd(8e-6)),               proba_post),
    "mh":   ("X",  fit_proba,   dict(make=sgd(1e-5, "modified_huber")), proba_post),
    "sgds": ("XS", fit_proba,   dict(make=sgd(4e-6)),               proba_post),
    "cnb":  ("X",  fit_proba,   dict(make=lambda: ComplementNB(alpha=0.3)), ident),
    "cnbs": ("XS", fit_proba,   dict(make=lambda: ComplementNB(alpha=0.3)), ident),
    "nbs":  ("X",  fit_nbsvm,   dict(alpha=4e-6),                   ident),
    "ord":  ("X",  fit_ordinal, dict(alpha=2e-6),                   ident),
    "s3":   ("X3", fit_proba,   dict(make=sgd(1e-6)),               proba_post),
    "o3":   ("X3", fit_ordinal, dict(alpha=1e-6),                   ident),
}

def run_block(name):
    path = os.path.join(args.cache, f"blk_{args.mode}{'_n' + str(args.n) if args.n else ''}_{name}.npz")
    if os.path.exists(path):
        z = np.load(path); return z["tr"], z["ap"]
    mname, fn, kw, post = BLOCKS[name]
    XX = mat(mname)
    jobs = 1 if mname == "X3" else args.jobs                 # the big 1-3gram matrix: one fold at a time to save memory
    res = Parallel(n_jobs=jobs)(delayed(fn)(XX, tr_idx[a], tr_idx[b], ap_idx, **kw) for a, b in folds)
    out_tr = np.zeros((len(tr_idx), res[0][0].shape[1]), np.float32); out_ap = np.zeros((len(ap_idx), res[0][0].shape[1]), np.float32)
    for (a, b), (pb, pa) in zip(folds, res):
        out_tr[b] = pb; out_ap += pa / len(folds)
    out_tr, out_ap = post(out_tr).astype(np.float32), post(out_ap).astype(np.float32)
    np.savez(path, tr=out_tr, ap=out_ap)
    y = y_all[tr_idx]
    if out_tr.shape[1] == 4:   # ordinal: predict class = number of thresholds passed
        pr = (out_tr > 0.5).sum(1)
    else:
        pr = out_tr[:, :5].argmax(1)
    log(f"  block {name:5s} OOF macro F1 {macro_f1(y, pr):.4f}")
    return out_tr, out_ap

feats_tr, feats_ap, names = [], [], []
def add(ftr, fap, nm):
    feats_tr.append(np.asarray(ftr, np.float32)); feats_ap.append(np.asarray(fap, np.float32)); names.extend(nm)

order = {"X": 0, "XS": 1, "X3": 2}
todo = sorted(set(["rt"] + blocks), key=lambda b: (order[BLOCKS[b][0]], b != "rt"))   # group by matrix; rt always needed
for b in todo:
    if BLOCKS[b][0] not in _mats:                        # free the previous text matrix before building the next
        _mats.clear(); gc.collect()
    t, a = run_block(b)
    if b in blocks:
        add(t, a, [f"{b}_{i}" for i in range(t.shape[1])])
    if b == "rt":
        r_oof_score = t[:, 5]
    gc.collect()
_mats.clear(); gc.collect()

# ===================================================================== TARGET ENCODINGS (OOF)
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
    ap_out = feats(stats(tr_idx), ap_idx, 1 - 1 / len(folds))          # scale count to match OOF
    return tr_out, ap_out
for col, sh in [("reviewerID", 2.0), ("album_mbid", 5.0), ("artist_mbid", 5.0)]:
    t, a = encode(col, sh)
    add(t, a, [f"{col}_{s}" for s in ["mean", "n", "resid", "p1", "p2", "p3", "p4", "p5"]])

# ===================================================================== REVIEWER TIME-NEIGHBOURS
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

# ===================================================================== COUNTS + METADATA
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

Ztr = np.hstack(feats_tr); Zap = np.hstack(feats_ap); ytr = y_all[tr_idx]
n_ho = len(ho_idx); yho = y_all[ho_idx]
log("level-1 matrix", Ztr.shape, "blocks:", ",".join(blocks))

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

oobs, aps, imp = {}, {}, None
if "lr" in args.l2:
    sc = StandardScaler().fit(Ztr)
    lr = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced")
    oobs["lr"] = cross_val_predict(lr, sc.transform(Ztr), ytr, cv=3, method="predict_proba", n_jobs=1)
    aps["lr"] = lr.fit(sc.transform(Ztr), ytr).predict_proba(sc.transform(Zap))
    log(f"  LR  CV  macro F1 {macro_f1(ytr, oobs['lr'].argmax(1)):.4f}")
if "rf" in args.l2:
    rf = RandomForestClassifier(n_estimators=args.trees, min_samples_leaf=12, max_features=0.35, max_samples=0.5,
                                class_weight="balanced_subsample", oob_score=True, n_jobs=-1, random_state=SEED).fit(Ztr, ytr)
    oobs["rf"] = np.nan_to_num(rf.oob_decision_function_, nan=0.2); aps["rf"] = rf.predict_proba(Zap)
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    log(f"  RF  OOB macro F1 {macro_f1(ytr, oobs['rf'].argmax(1)):.4f}"); del rf; gc.collect()
if "et" in args.l2:
    et = ExtraTreesClassifier(n_estimators=args.trees, min_samples_leaf=8, max_features=0.5, max_samples=0.5, bootstrap=True,
                              class_weight="balanced_subsample", oob_score=True, n_jobs=-1, random_state=SEED).fit(Ztr, ytr)
    oobs["et"] = np.nan_to_num(et.oob_decision_function_, nan=0.2); aps["et"] = et.predict_proba(Zap)
    log(f"  ET  OOB macro F1 {macro_f1(ytr, oobs['et'].argmax(1)):.4f}"); del et; gc.collect()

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
    if imp is not None: print(imp.head(25))
else:
    ss = pd.read_csv(os.path.join(args.data, "sample_submission.csv"))
    ss["Score"] = ss["id"].map(dict(zip(df["id"].values[ap_idx], pred + 1))).astype(int)
    ss.to_csv(args.out, index=False)
    log("wrote", args.out, ss["Score"].value_counts(normalize=True).sort_index().round(3).to_dict())
