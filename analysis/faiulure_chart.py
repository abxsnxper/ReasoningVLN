import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("failure_counts.csv")
print("Read", len(df), "rows from failure_counts.csv")
print(df)

# strip cells like "2206 (64.1% miss)" or "not measured" down to a plottable number
def to_num(x):
    s = str(x).strip()
    if s == "" or "not" in s.lower() or "n/a" in s.lower():
        return 0
    return int(s.split()[0].replace('%',''))

df["count"] = df["Count"].apply(to_num)

keep = ["V1","V2","V5","V6","V6 (perc=flash)","V6 (perc=plus)"]
df = df[df["Run"].isin(keep)]
# pivot: rows = failure type, columns = condition, so bars group by failure
pivot = df.pivot_table(index="Failure", columns="Run", values="count", aggfunc="sum", fill_value=0)

ax = pivot.plot(kind="bar", figsize=(13,7))
ax.set_ylabel("Count (steps, val_unseen)")
ax.set_title("Failure counts by type and condition (val_unseen)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Condition", bbox_to_anchor=(1.01,1), loc="upper left")
plt.tight_layout()
plt.savefig("failure_counts_chart.png", dpi=150)
print("saved failure_counts_chart.png")