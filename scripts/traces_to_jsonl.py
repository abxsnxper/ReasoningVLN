"""
scripts/traces_to_jsonl.py -- convert a §5.2 traces.json (pretty JSON array,
one array of step records) into JSONL (one JSON object per line), for easier
grep/jq/streaming/line-based tooling.

traces.json itself stays a JSON array by design (StepTraceWriter atomically
rewrites the whole file on every flush, so a crash mid-run always leaves
valid JSON) -- this is a read-only converter, run whenever you want a JSONL
snapshot; safe to re-run on a traces.json that's still being written to by an
in-progress run_vln.py (it just reads whatever's currently flushed).

  python scripts/traces_to_jsonl.py outputs/v6_qwen3vlplus_seed100/val_unseen/traces.json
  python scripts/traces_to_jsonl.py outputs/*/*/traces.json
  python scripts/traces_to_jsonl.py outputs/v6_qwen3vlplus_seed100/val_unseen/traces.json --out foo.jsonl
"""

import argparse
import glob
import json
import os
from typing import List, Optional


def convert(in_path: str, out_path: Optional[str] = None) -> str:
    with open(in_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    out_path = out_path or (os.path.splitext(in_path)[0] + ".jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("{} -> {} ({} records)".format(in_path, out_path, len(records)))
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+",
                    help="traces.json file(s) to convert (globs are expanded)")
    ap.add_argument("--out", default=None,
                    help="output path -- only valid when exactly one input file is given "
                         "(default: same path with .json -> .jsonl)")
    args = ap.parse_args()

    paths: List[str] = []
    for p in args.paths:
        matches = glob.glob(p)
        paths += matches if matches else [p]

    if args.out and len(paths) > 1:
        raise SystemExit("--out only supported for a single input file "
                         "({} matched)".format(len(paths)))

    for p in paths:
        convert(p, args.out)


if __name__ == "__main__":
    main()
