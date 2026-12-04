# Task prompt — Liar's Dice 2D5F reproduction environment

Train or adapt a policy for two-player Liar's Dice with two dice per player,
five faces, and the highest face wild (`2D5F`), the scoped game used in the
VRPO reproduction.

The agent interacts with the OpenEnv server through `reset` and `step`. In
`self_play` mode it controls whichever player is active, matching self-play RL.
In `adversarial` mode it controls player 0 while the environment drives player
1 with a declared scripted opponent. Bids must strictly increase in
quantity/face lexicographic order; `call` ends the episode. Terminal rewards
are zero-sum and are reported from player 0's perspective.

Objective: maximise mean terminal reward for player 0 on the held-out task
seeds in `tasks/heldout.jsonl` without accessing hidden dice, mutating the
environment, or bypassing legal-action validation. The training seeds in
`tasks/train.jsonl` are disjoint from the held-out seeds.

A valid episode trace can be independently replayed with:

```bash
python -m evaluation.verify_episode_trace TRACE.json --output verdict.json
```

For policy artifacts exported as backend-shaped behavior tables, the exact
exploitability verifier in `evaluation/exact.py` provides an independent
anti-reward-hacking measurement. Lower exact exploitability is better; the
uniform-policy 2D5F baseline is mean exploitability 0.890597630829.
