import pandas as pd
import matplotlib.pyplot as plt

# read the finalised perceiver split
df = pd.read_csv("v6_perceiver.csv")

# the count columns have text like "2445 (64.4%)" on the miss row —
# strip to just the leading integer so they plot
def to_int(x):
    return int(str(x).split()[0].replace('%','')) if str(x).strip() not in ('', 'nan') else 0

df["flash"] = df["flash_count"].apply(to_int)
df["plus"]  = df["plus_count"].apply(to_int)

# plot grouped bars
ax = df.plot(x="error_type", y=["flash", "plus"], kind="bar", figsize=(11,6))
ax.set_ylabel("Count (steps)")
ax.set_title("Perceiver split: failure counts, flash vs plus (V6, val_unseen)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("perceiver_split_chart.png", dpi=150)
print("saved perceiver_split_chart.png")