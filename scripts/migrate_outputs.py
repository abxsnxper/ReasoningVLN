"""
migrate_outputs.py -- Step 2 of the 2026-08-27 condition renumbering
(real V2/V3/V3_1/V4 -> V5/V6/V6_1/V7, V0/V1 unchanged). Existing run dirs
under outputs/<cond>_<model>_seed<seed>/ whose <cond> is a moved id are
COPIED (never moved, never deleted) to a new dir under the new id, with the
id label rewritten inside the copy's trace files:

  outputs/v2_qwen3vlplus_seed100/  ->  outputs/v5_qwen3vlplus_seed100/
    traces.json:           every record's "run_id" field, prefix rewritten
    traces.jsonl:          same as traces.json, JSONL form (derived companion
                           written by scripts/traces_to_jsonl.py) -- same fix
    traces_episodes.jsonl: every record's "run_condition" field, exact-label rewritten
    config.json (if present): "run_id" prefix + "condition" exact-label rewritten

Nothing else is touched -- no trace content, metrics, seeds, episode ids, or
step data changes. The OLD directory is left exactly as it was; nothing here
ever deletes or writes into it.

Idempotent: if the destination dir already exists, that source dir is skipped
(pass --force to overwrite). Every migration is printed to stdout.

  python scripts/migrate_outputs.py            # do it
  python scripts/migrate_outputs.py --dry-run   # show what would happen, touch nothing
"""

import argparse
import glob
import json
import os
import re
import shutil

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OUTPUTS_DIR = os.path.join(_PROJECT_ROOT, "outputs")

# Directory-name prefix rewrites, longest/most-specific first so "v3_1_" is
# matched before the shorter "v3_" would otherwise consume it.
PREFIX_MAP = [
    (re.compile(r"^v3_1_"), "v6_1_"),
    (re.compile(r"^v2_"), "v5_"),
    (re.compile(r"^v3_"), "v6_"),
    (re.compile(r"^v4_"), "v7_"),
]

# Exact-string label rewrites for the fields INSIDE trace files (run_condition,
# config.json's "condition"). Two spellings of the V3.1 label pre-existed
# (underscore in traces, dot in config.json) and both map forward.
LABEL_MAP = {
    "V2": "V5",
    "V3": "V6",
    "V3_1": "V6_1",
    "V3.1": "V6.1",
    "V4": "V7",
}


def new_dir_name(old_name: str):
    for pattern, repl in PREFIX_MAP:
        if pattern.match(old_name):
            return pattern.sub(repl, old_name, count=1)
    return None  # not a moved id -- V0_/V1_/anything else is left alone


def rewrite_run_id(run_id: str) -> str:
    """Rewrites just the leading condition-id token of a run_id string, e.g.
    "v2_qwen3vlplus_seed100" -> "v5_qwen3vlplus_seed100". Leaves everything
    after the first underscore untouched, whatever it is."""
    for pattern, repl in PREFIX_MAP:
        if pattern.match(run_id):
            return pattern.sub(repl, run_id, count=1)
    return run_id


def migrate_traces_json(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    n = 0
    for rec in records:
        if "run_id" in rec:
            new = rewrite_run_id(rec["run_id"])
            if new != rec["run_id"]:
                rec["run_id"] = new
                n += 1
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    return n


def migrate_traces_jsonl(path: str) -> int:
    """traces.jsonl -- the JSONL companion to traces.json (written by
    scripts/traces_to_jsonl.py), one per-step record per line, each carrying
    the same "run_id" field traces.json's records do. Same fix, JSONL form."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    n = 0
    out_lines = []
    for line in lines:
        rec = json.loads(line)
        if "run_id" in rec:
            new = rewrite_run_id(rec["run_id"])
            if new != rec["run_id"]:
                rec["run_id"] = new
                n += 1
        out_lines.append(json.dumps(rec, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    return n


def migrate_episodes_jsonl(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    n = 0
    out_lines = []
    for line in lines:
        rec = json.loads(line)
        if rec.get("run_condition") in LABEL_MAP:
            rec["run_condition"] = LABEL_MAP[rec["run_condition"]]
            n += 1
        out_lines.append(json.dumps(rec, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    return n


def migrate_config_json(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    changed = 0
    if "run_id" in cfg:
        new = rewrite_run_id(cfg["run_id"])
        if new != cfg["run_id"]:
            cfg["run_id"] = new
            changed += 1
    if cfg.get("condition") in LABEL_MAP:
        cfg["condition"] = LABEL_MAP[cfg["condition"]]
        changed += 1
    if changed:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    return changed


def migrate_one(old_dir: str, new_dir: str, dry_run: bool) -> dict:
    log = {"old": old_dir, "new": new_dir, "traces_rewritten": 0,
          "traces_jsonl_rewritten": 0, "episodes_rewritten": 0,
          "config_rewritten": 0, "files_copied": 0}

    if dry_run:
        print("[dry-run] would copy {} -> {}".format(old_dir, new_dir))
        return log

    shutil.copytree(old_dir, new_dir)
    log["files_copied"] = sum(len(files) for _, _, files in os.walk(new_dir))

    for traces_path in glob.glob(os.path.join(new_dir, "**", "traces.json"), recursive=True):
        log["traces_rewritten"] += migrate_traces_json(traces_path)
    for jsonl_path in glob.glob(os.path.join(new_dir, "**", "traces.jsonl"), recursive=True):
        log["traces_jsonl_rewritten"] += migrate_traces_jsonl(jsonl_path)
    # *_episodes.jsonl AND its .bak backups (written by aggregate.py --relabel)
    # -- same schema (run_condition field), same fix.
    for ep_path in (glob.glob(os.path.join(new_dir, "**", "*_episodes.jsonl"), recursive=True)
                    + glob.glob(os.path.join(new_dir, "**", "*_episodes.jsonl.bak"), recursive=True)):
        log["episodes_rewritten"] += migrate_episodes_jsonl(ep_path)
    for cfg_path in glob.glob(os.path.join(new_dir, "config.json")):
        log["config_rewritten"] += migrate_config_json(cfg_path)

    print("copied {} -> {}  ({} files; run_id fixed in {} step records "
         "({} in traces.jsonl), run_condition fixed in {} episode records, "
         "config.json fixed: {})".format(
        old_dir, new_dir, log["files_copied"], log["traces_rewritten"],
        log["traces_jsonl_rewritten"], log["episodes_rewritten"],
        bool(log["config_rewritten"])))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would happen, touch nothing")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing destination dir instead of skipping it")
    args = ap.parse_args()

    if not os.path.isdir(_OUTPUTS_DIR):
        print("no outputs/ dir found at", _OUTPUTS_DIR)
        return

    candidates = sorted(
        d for d in os.listdir(_OUTPUTS_DIR)
        if os.path.isdir(os.path.join(_OUTPUTS_DIR, d)) and new_dir_name(d) is not None
    )
    if not candidates:
        print("nothing to migrate -- no outputs/ dir has a moved-id prefix (v2_/v3_/v4_).")
        return

    logs = []
    for old_name in candidates:
        old_dir = os.path.join(_OUTPUTS_DIR, old_name)
        new_name = new_dir_name(old_name)
        new_dir = os.path.join(_OUTPUTS_DIR, new_name)

        if os.path.exists(new_dir):
            if args.force:
                if args.dry_run:
                    print("[dry-run] would remove existing {} and re-copy".format(new_dir))
                else:
                    shutil.rmtree(new_dir)
            else:
                print("SKIP (already migrated): {} -> {} exists".format(old_dir, new_dir))
                continue

        logs.append(migrate_one(old_dir, new_dir, args.dry_run))

    if not args.dry_run:
        n = len([l for l in logs if l["files_copied"]])
        print("\n{} directory(ies) migrated. Old directories were left in place -- "
             "verify with scripts/aggregate.py, then delete them yourself when satisfied."
             .format(n))


if __name__ == "__main__":
    main()
