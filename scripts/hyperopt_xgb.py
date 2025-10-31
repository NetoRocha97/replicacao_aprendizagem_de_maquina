import os
import time
import joblib
import json
import numpy as np
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.metrics import log_loss
from xgboost import XGBClassifier
from preprocess import load_blastchar, make_preprocessor
from sklearn.model_selection import train_test_split


def get_space():
    """Espaço de busca dos hiperparâmetros"""
    return {
        "n_estimators": hp.quniform("n_estimators", 100, 1500, 1),
        "eta": hp.loguniform("eta", np.log(0.001), np.log(0.3)),
        "max_depth": hp.quniform("max_depth", 2, 12, 1),
        "subsample": hp.uniform("subsample", 0.5, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0),
        "min_child_weight": hp.loguniform("min_child_weight", np.log(0.1), np.log(10)),
        "gamma": hp.uniform("gamma", 0.0, 5.0),
    }


def objective(params):
    """Função objetivo do HyperOpt (minimiza logloss)"""
    params = {k: int(v) if k in ("n_estimators", "max_depth") else float(v) for k, v in params.items()}
    model = XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        n_jobs=4,
        random_state=SEED,
        **params,
    )
    model.fit(X_train_prep, y_train)
    proba = model.predict_proba(X_val_prep)[:, 1]
    loss = log_loss(y_val, proba)
    return {"loss": loss, "status": STATUS_OK, "params": params}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="blastchar")
    parser.add_argument("--n_evals", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    SEED = args.seed
    np.random.seed(SEED)
    os.makedirs("../results/trials", exist_ok=True)

    X, y = load_blastchar()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    pre = make_preprocessor(X)
    X_train_prep = pre.fit_transform(X_train)
    X_val_prep = pre.transform(X_val)

    print(f"\nIniciando busca de hiperparâmetros com {args.n_evals} avaliações...\n")
    trials = Trials()
    best = fmin(
        fn=objective,
        space=get_space(),
        algo=tpe.suggest,
        max_evals=args.n_evals,
        trials=trials,
        rstate=np.random.default_rng(SEED),
)

    joblib.dump(trials, f"../results/trials/{args.dataset}_xgb_trials_seed{SEED}.pkl")
    with open(f"../results/trials/{args.dataset}_xgb_best_seed{SEED}.json", "w") as f:
        json.dump(best, f, indent=2)

    print("\n[OK] Busca concluída!")
    print(f"Melhores parâmetros salvos em ../results/trials/{args.dataset}_xgb_best_seed{SEED}.json")
