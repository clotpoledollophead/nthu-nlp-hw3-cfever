# Written with help from Claude (Anthropic), a generative AI assistant.
# 53 (CPU check): 41c's final step with LightGBM or CatBoost in place of XGBoost. Fixed before results: same features, folds
# (id blocks of 20, 5 folds), 5 seeds, rule (margin < 0.2, switch at >= 0.8); matching settings (depth 3, lr 0.05, 120 rounds,
# 0.8 row / column sampling). Bar: CV dev mean >= 2353.8 (41c 2350.8 + 3). Input: step41c.pkl, dumped from the 41c Kaggle notebook.
import json, pickle, sys, numpy as np
D = pickle.load(open(sys.argv[1], "rb"))
X, y, ok, d_cand, blocks = D["X"], D["y"], D["ok"], D["d_cand"], D["blocks"]
gold, found, BASE, CAND = D["gold"], D["found"], D["BASE"], D["CAND"]
strict = lambda p: int(((p == gold) & found).sum())
def apply_rule(sp, prob, max_margin=0.2, share=0.8):
    pred = BASE[sp].copy(); cand, pairs, _, mg = CAND[sp]
    for n, (i, pair) in enumerate(zip(cand, pairs)):
        if mg[i] >= max_margin: continue
        cur = int(pred[i]); other = pair[1] if cur == pair[0] else pair[0]
        if (prob[n] if other == pair[1] else 1 - prob[n]) >= share: pred[i] = other
    return pred
import xgboost as xgb, lightgbm as lgb, catboost as cb
XGB = dict(objective="binary:logistic", verbosity=0, nthread=8, eta=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
def fit_predict(kind, rows, Xp, seed):
    Xt, yt = X["dev"][rows], y[rows]
    if kind == "xgboost":
        return xgb.train(dict(XGB, seed=seed), xgb.DMatrix(Xt, label=yt), 120).predict(xgb.DMatrix(Xp))
    if kind == "lightgbm":
        params = dict(objective="binary", learning_rate=0.05, max_depth=3, num_leaves=8, bagging_fraction=0.8, bagging_freq=1,
                      feature_fraction=0.8, min_sum_hessian_in_leaf=5, seed=seed, verbose=-1, num_threads=8)
        return lgb.train(params, lgb.Dataset(Xt, label=yt), num_boost_round=120).predict(Xp)
    m = cb.CatBoostClassifier(iterations=120, learning_rate=0.05, depth=3, rsm=0.8, bootstrap_type="Bernoulli", subsample=0.8,
                              random_seed=seed, verbose=0, thread_count=8)
    return m.fit(Xt, yt).predict_proba(Xp)[:, 1]
J = {o["id"]: o["judged"] for o in json.load(open("analysis/cpu_checks/judged110.json")) if o["judged"] != "-"}
J.update({int(k): x for k, x in json.load(open("analysis/cpu_checks/judged49.json"))["verdicts"].items() if x != "?" and int(k) not in J})
ids = D["test_ids"]; LAB = "SRN"
t41 = D["tpred"]
print(f"cached 41c: CV {[strict(apply_rule('dev', p)) for p in D['cv_probs']]}")
for kind in ("xgboost", "lightgbm", "catboost"):
    hits = []
    for seed in range(5):
        rng = np.random.RandomState(seed); ub = np.unique(blocks[d_cand]); rng.shuffle(ub)
        fold_of = {b: n % 5 for n, b in enumerate(ub)}; fk = np.array([fold_of[blocks[i]] for i in d_cand])
        prob = np.zeros(len(d_cand))
        for k in range(5):
            if (fk == k).any(): prob[fk == k] = fit_predict(kind, (fk != k) & ok, X["dev"][fk == k], seed)
        hits.append(strict(apply_rule("dev", prob)))
    tp = np.mean([fit_predict(kind, ok, X["test"], s) for s in range(5)], 0)
    tl = apply_rule("test", tp)
    ch = [n for n in range(len(ids)) if ids[n] < 32000 and tl[n] != BASE["test"][n]]
    jj = [n for n in ch if ids[n] in J]
    print(f"{kind:9s} CV dev {hits} mean {np.mean(hits):.1f} | test changed vs 29e {len(ch)}, vs 41c {int((tl != t41).sum())}"
          f" | judged {len(jj)}: new right {sum(LAB[int(tl[n])] == J[ids[n]] for n in jj)}, 29e right {sum(LAB[int(BASE['test'][n])] == J[ids[n]] for n in jj)}")
