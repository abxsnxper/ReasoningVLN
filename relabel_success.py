"""
relabel_success.py -- add plan-defined success/SPL to each episode record.

Per HTML §6.3: success_plan = 1 if final distance_to_goal <= 3.0m else 0.
SPL recomputed with that success. Original habitat fields are preserved:
  success        -> kept as-is (habitat, stop-based)
  success_plan   -> NEW, plan §6.3 (DTG-based)
  spl            -> kept as-is (habitat)
  spl_plan       -> NEW, recomputed with success_plan

  python relabel_success.py --runs outputs           # all runs, in place
  python relabel_success.py --episodes a.jsonl b.jsonl

Writes back to the same files (a .bak copy is made once).
"""

import argparse, glob, json, os, shutil

# habitat-lab/outputs/ is where run_vln.py actually writes runs.
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat-lab"))

RADIUS = 3.0
FWD = 0.25


def path_len(ep):
    return sum(1 for s in ep.get("steps", []) if s.get("action") == "move_forward") * FWD


def relabel(path):
    eps = [json.loads(l) for l in open(path) if l.strip()]
    for e in eps:
        m = e.setdefault("metrics", {})
        d = m.get("distance_to_goal")
        S = 1.0 if (d is not None and d <= RADIUS) else 0.0
        geo = e.get("geodesic_distance")
        p = path_len(e)
        m["success_plan"] = S
        m["spl_plan"] = (geo / max(p, geo)) if (S == 1.0 and geo) else 0.0
    if not os.path.exists(path + ".bak"):
        shutil.copy(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        for e in eps:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    n = sum(1 for e in eps if e["metrics"]["success_plan"] == 1.0)
    print(f"{path}: {n}/{len(eps)} success_plan (SR {n/len(eps):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["outputs"])
    ap.add_argument("--episodes", nargs="*", default=[])
    a = ap.parse_args()
    files = list(a.episodes)
    for r in a.runs:
        if os.path.isdir(r):
            files += glob.glob(os.path.join(r, "**", "*_episodes.jsonl"), recursive=True)
        elif r.endswith(".jsonl"):
            files.append(r)
    for f in sorted(set(files)):
        relabel(f)


if __name__ == "__main__":
    main()