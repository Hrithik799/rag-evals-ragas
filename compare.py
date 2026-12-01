import pandas as pd

a = pd.read_csv("results/cs1000_scores.csv")
b = pd.read_csv("results/cs500_scores.csv")
cols = list(a.select_dtypes("number").columns)

print("NaN counts  cs1000:", a[cols].isna().sum().sum(), " cs500:", b[cols].isna().sum().sum())

ok = a[cols].notna().all(axis=1) & b[cols].notna().all(axis=1)
print(f"Rows used (valid in both): {ok.sum()}/{len(a)}\n")

print(f"{'metric':40s}{'cs1000':>9s}{'cs500':>9s}{'delta':>9s}")
for c in cols:
    x, y = a.loc[ok, c].mean(), b.loc[ok, c].mean()
    print(f"{c:40s}{x:9.3f}{y:9.3f}{y - x:+9.3f}")

print("\nPer question (cs1000 -> cs500):")
p, r = "llm_context_precision_with_reference", "context_recall"
for i in range(len(a)):
    q = str(a.loc[i, "user_input"])[:42]
    print(f"{i:2d} {q:42s} prec {a.loc[i, p]:.2f}->{b.loc[i, p]:.2f}   recall {a.loc[i, r]:.2f}->{b.loc[i, r]:.2f}")