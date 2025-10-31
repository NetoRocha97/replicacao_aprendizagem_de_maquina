import joblib
import pandas as pd
from time import time
from sklearn.metrics import log_loss, accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_blastchar, make_preprocessor, split_data

X, y = load_blastchar()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

pre = make_preprocessor(X)
X_train_prep = pre.fit_transform(X_train)
X_val_prep = pre.transform(X_val)
X_test_prep = pre.transform(X_test)

models = {
    "LogReg": LogisticRegression(max_iter=2000),
    "RandomForest": RandomForestClassifier(n_estimators=300),
    "XGBoost": XGBClassifier(eval_metric='logloss', n_estimators=500),
    "LightGBM": LGBMClassifier(n_estimators=500),
    "CatBoost": CatBoostClassifier(verbose=0, iterations=500)
}

results = []

for name, model in models.items():
    print(f"\nTreinando {name}...")
    start = time()
    model.fit(X_train_prep, y_train)
    train_time = time() - start

    y_pred_proba = model.predict_proba(X_test_prep)[:,1]
    y_pred = (y_pred_proba > 0.5).astype(int)
    acc = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_pred_proba)

    print(f"{name} - Acurácia: {acc:.4f} | LogLoss: {loss:.4f} | Tempo: {train_time:.2f}s")

    results.append({
        "Modelo": name,
        "Accuracy": acc,
        "LogLoss": loss,
        "TempoTreino_s": train_time
    })

results_df = pd.DataFrame(results)
results_df.to_csv("results/blastchar_results.csv", index=False)
joblib.dump(models, "results/blastchar_models.pkl")
print("\n[OK] Resultados salvos em results/blastchar_results.csv")
