"""
gt_smoke_report.py -- inspect the ground-truth-perceiver smoke run (READ-ONLY,
no API calls).

Prints 3 example steps: the ground-truth landmark list, the reasoner prompt
rebuilt with the SAME prompt_builder functions the rollout uses (handoff text
included), and the reasoner's raw output. Then the image-blind check:
  - rollout.call_reasoner_v6 runs pb.assert_no_image_content on every outgoing
    reasoner message and RAISES otherwise, so a finished run means it passed
    on every call; this script also re-runs it on each rebuilt message;
  - PSR must be 1.0 on every step (the list is built from the same mask check).

  python analysis/gt_smoke_report.py [traces_dir]
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from vln_grounding import metrics as M  # noqa: E402
from vln_grounding import prompt_builder as pb  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    _ROOT, "outputs", "v6_qwen3vlplus_seed100_percgroundtruth", "val_unseen_smoke")
MAX_STEPS = 60

steps = {(str(s["episode_id"]), s["step_id"]): s for s in M.load_steps(os.path.join(D, "traces.jsonl"))}
eps = M.load_jsonl(os.path.join(D, "traces_episodes.jsonl"))

rows = []  # (episode, step, landmarks, prompt, raw_output, psr)
for ep in eps:
    history = []
    for s in ep["steps"]:
        tr = steps[(str(ep["episode_id"]), s["step"])]
        p = tr.get("perceiver") or {}
        if (tr.get("loop_break") or {}).get("loop_break_fired") or "landmarks" not in p:
            history.append(s["action"])  # forced action, no reasoner call
            continue
        prompt = pb.build_reasoner_prompt_v6(
            ep["instruction"], s["step"], MAX_STEPS, history,
            bool(ep["steps"][s["step"] - 1].get("collision")) if s["step"] else False,
            p["landmarks"], p.get("carried_forward", False), "text_list")
        pb.assert_no_image_content([{"role": "system", "content": pb.REASONER_SYSTEM_V6},
                                    {"role": "user", "content": prompt}])
        rows.append((ep["episode_id"], s["step"], p["landmarks"], prompt,
                     s.get("raw_model_text", ""), p.get("psr")))
        history.append(s["action"])

# 3 examples: first step, and two spread-out steps with non-empty lists
nonempty = [r for r in rows if r[2]]
picks = [rows[0]] + nonempty[len(nonempty) // 3: len(nonempty) // 3 + 1] + nonempty[-1:]
for ep_id, step, lms, prompt, raw, psr in picks:
    print("=" * 90)
    print("episode {} step {}   PSR={}".format(ep_id, step, psr))
    print("--- ground-truth landmark list ---")
    print(json.dumps(lms, indent=1))
    print("--- reasoner prompt (handoff text is the 'Perceived landmarks' block) ---")
    print(prompt)
    print("--- reasoner output ---")
    print(raw)

print("=" * 90)
n_forced = sum(len(e["steps"]) for e in eps) - len(rows)
bad_psr = [(r[0], r[1], r[5]) for r in rows if r[2] and r[5] != 1.0]
print("episodes={}  reasoner calls={}  loop-breaker steps (no reasoner call)={}".format(
    len(eps), len(rows), n_forced))
print("image-blind: run completed (assert raises on any image block) + re-check passed on "
      "all {} rebuilt messages".format(len(rows)))
print("empty landmark lists: {}/{}".format(sum(1 for r in rows if not r[2]), len(rows)))
unannot = sum(1 for s in steps.values()
              if json.loads((s.get("perceiver") or {}).get("raw_text") or "{}").get("n_semantic_ids", 2) <= 1)
print("blank frames (n_semantic_ids <= 1: wall contact or unannotated mesh): {}".format(unannot))
print("PSR != 1.0 on non-empty steps: {}".format(bad_psr or "none"))
for e in eps:
    print("episode {}: R2R-CE success={} final DTG={:.2f} steps={}".format(
        e["episode_id"], M.r2r_success(e), e["metrics"]["distance_to_goal"], len(e["steps"])))
