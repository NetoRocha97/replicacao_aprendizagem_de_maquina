import os
import json
import numpy as np
import pandas as pd

RESULTS_DIR = "../results/final"

files = [f for f in os.listdir(RESULTS_DIR) if f.endswith(".json")]

results = []
for fname in files:
    with open(os.path.join(RESULTS_DIR, fname), "r") as f:
        data = json.load(f)
        results.append({
            "seed": data["seed"],
            "logloss": data["test_logloss"],
            "accuracy": data["test_accuracy"]
        })

df = pd.DataFrame(results)

mean_logloss = df["logloss"].mean()
std_logloss = df["logloss"].std()
mean_acc = df["accuracy"].mean()
std_acc = df["accuracy"].std()

print("\n=== Resultados agregados (XGBoost - Blastchar) ===")
print(df)
print("\nMédias ± Desvio padrão:")
print(f"LogLoss ×100: {mean_logloss:.2f} ± {std_logloss:.2f}")
print(f"Acurácia: {mean_acc:.4f} ± {std_acc:.4f}")

out_path = os.path.join(RESULTS_DIR, "aggregate_results.csv")
df.to_csv(out_path, index=False)
print(f"\nTabela salva em: {out_path}")
