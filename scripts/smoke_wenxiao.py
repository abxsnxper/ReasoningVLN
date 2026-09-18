"""
1-message smoke test for the wenxiao gateway (qwenvl.wenxiao.link).

Sends a single image+text turn over the wenxiao OpenAI-compatible endpoint
and prints the raw response, so auth/transport can be confirmed before
kicking off a real rollout. Separate from smoke_dashscope.py since this is a
different gateway with its own key/model set.

Usage:
    export QWENVL_API_KEY=sk-...
    python scripts/smoke_wenxiao.py
    python scripts/smoke_wenxiao.py --model qwen3-vl-4b
"""

import argparse
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from vln_grounding.vlm_client import VLMClient

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3-vl-4b")
    args = ap.parse_args()

    client = VLMClient(model=args.model, condition="V0", enable_thinking=False,
                       gateway="wenxiao")

    # A trivial synthetic frame -- this is only checking auth/transport, not
    # vision quality.
    rgb = np.full((256, 256, 3), 255, dtype=np.uint8)
    rgb[64:192, 64:192] = [220, 20, 20]  # a red square in the middle

    print("Sending 1 message to {} via {} ...".format(
        args.model, client.client.base_url))
    result = client.act(
        rgb=rgb,
        instruction="Say what color the square is, then choose an action.",
        step=0, max_steps=1, history=[], collided=False,
    )

    print("\n--- raw response ---")
    print(result.raw_text)
    print("\n--- parsed ---")
    print("action      :", result.action, "(valid={})".format(result.action_valid))
    print("parse_ok    :", result.parse_ok, result.parse_error or "")
    print("latency_s   :", result.latency_s)
    print("model       :", result.model)

    if not result.parse_ok:
        print("\nWARNING: response did not parse as expected JSON -- see raw "
              "response above. This can still mean auth/transport is fine.")
    print("\nSmoke test complete.")


if __name__ == "__main__":
    main()
