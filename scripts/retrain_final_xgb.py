import argparse
import os
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score
from preprocess import load_blastchar

parser = argparse.ArgumentParser(description="Re-treina o modelo XGBoost final com base nos melhores parâmetros encontrados.")
parser.add_argument("--seed", type=int, default=42, help="Seed aleatória para reprodutibilidade")
args = parser.parse_args()

SEED = args.seed
DATASET = "blastchar"

print(f"\nCarregando dataset '{DATASET}' com seed {SEED}...")
X, y = load_blastchar()

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

best_params = {
    "colsample_bytree": 0.9455746297888614,
    "eta": 0.10958243356865047,
    "gamma": 2.86364059503943,
    "max_depth": 4,
    "min_child_weight": 1.719181394908386,
    "n_estimators": 203,
    "subsample": 0.5734813936425138,
}

print("\nMelhores parâmetros encontrados:")
for k, v in best_params.items():
    print(f"  {k}: {v}")

print("\nTreinando modelo XGBoost final...")
model = XGBClassifier(
    random_state=SEED,
    use_label_encoder=False,
    eval_metric="logloss",
    **best_params
)

model.fit(X_train, y_train)

y_pred_proba = model.predict_proba(X_test)
y_pred = np.argmax(y_pred_proba, axis=1)

test_logloss = log_loss(y_test, y_pred_proba) * 100
test_acc = accuracy_score(y_test, y_pred)

print(f"\nRe-treino completo!")
print(f"LogLoss (x100): {test_logloss:.2f}")
print(f"Acurácia: {test_acc:.4f}")

os.makedirs("../results/final", exist_ok=True)

summary = {
    "dataset": DATASET,
    "seed": SEED,
    "test_logloss": test_logloss,
    "test_accuracy": test_acc,
    "best_params": best_params
}

out_path_json = f"../results/final/{DATASET}_xgb_final_summary_seed{SEED}.json"
out_path_model = f"../results/final/{DATASET}_xgb_final_model_seed{SEED}.pkl"

with open(out_path_json, "w") as f:
    json.dump(summary, f, indent=2)

joblib.dump(model, out_path_model)

print(f"\nResultados salvos em:")
print(f"  {out_path_json}")
print(f"  {out_path_model}")
