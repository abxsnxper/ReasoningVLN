## Decision-doubt (Jin's "doubt the decision" idea) — mode A: self-reflection

Tested mode A (after the reasoner picks an action, re-prompt it "are you sure?"
and let it revise). Smoke on val_seen (partial run, ~9 steps observed before the
run stalled on a hung API call).

Finding: self-reflection mostly RE-CONFIRMS rather than usefully revising.
Of ~9 steps, the model kept its original action ~7 times (changed=False), revising
only on the first 2. Mechanism is sound (re-prompt at the decision seam, zero
env.step cost), but the model rarely changes its mind when asked to reconsider.

Interpretation: consistent with the earlier anti-calibrated-confidence finding
(the perceiver/model is more confident when wrong than when right). A model that
can't tell when it's wrong can't usefully doubt itself — so pure self-doubt hits
the same wall that perception-side re-observation ("think twice") hit on view-
stable hallucinations.

Status / next: mode B (externally-triggered doubt — reconsider when the agent is
stuck/spinning or the cited landmark is instruction-inconsistent, i.e. an
independent signal rather than the model's own confidence) is the variant that
might actually work, since it doesn't rely on the model's self-assessment. NOT yet
tested — blocked on two bugs to fix first: (1) API calls hang with no timeout
(stalled the mode A smoke), (2) the agent spins in place (alternating-turn
loop-breaker blind spot) which runs episodes to max steps and makes every smoke
slow. Fix both, then run mode B and compare confirm/revise + SR/SPL/NE against
mode A.
