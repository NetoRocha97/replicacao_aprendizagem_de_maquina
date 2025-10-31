import pandas as pd

df = pd.read_csv("results/blastchar_results.csv")
print("\n===== RESULTADOS FINAIS =====\n")
print(df.sort_values("LogLoss"))
