---
license: apache-2.0
tags:
- rl-environment
- openenv
- neurips-2026
- reproduction
- vrpo
- imperfect-information
- games
- arxiv:2605.19235
---

# Liar's Dice 2D5F OpenEnv environment

OpenEnv environment for the VRPO reproduction paper (`2605.19235`). It implements
the scoped reproduction vehicle: two-player Liar's Dice, two dice per player,
five faces, and the highest face wild.

The environment has two complementary parts:

1. a lightweight OpenEnv/FastAPI game server for agent interaction and training;
2. a self-contained exact exploitability evaluator for backend-shaped behavior
   tables, with no dependency on the authors' compiled `nanopokerlib`.

## Game contract

- `reset(seed=...)` starts a fresh episode. Starting player alternates across
  resets, matching the authors' training-core round-robin. Pass
  `start_player=0` or `start_player=1` to pin it.
- The agent sees only the active viewer's private dice, the public bid history,
  the active player, and legal actions. Episode seeds are accepted by `reset`
  for reproducibility but are not exposed in observations or client-visible
  state, because seed visibility would leak hidden information in this
  deterministic implementation.
- A bid is `{action_type: "bid", quantity: q, face: f}`. Bids must strictly
  improve lexicographically: higher quantity, or the same quantity with a higher
  face.
- `{action_type: "call"}` ends the round. For a non-wild bid, dice equal to the
  bid face or the wild face count. For a wild-face bid, only wild dice count.
- If the number of matching dice is at least the bid quantity, the bidder wins;
  otherwise the caller wins. Rewards are zero-sum and reported from player 0's
  perspective (+1 win, -1 loss) in the base `reward` channel.
- Dice seeding is deterministic within this environment, but seed values are not
  claimed to be bit-compatible with the authors' C++ `std::mt19937` rollout RNG.

Unlike the authors' auto-resetting training-core frame, terminal `CALL` returns
`done=True`; call `reset()` explicitly for the next episode. This follows normal
Gym/OpenEnv semantics.

## Modes

`self_play` (default): the client controls whichever player is active and each
observation exposes that active player's private dice. This is the appropriate
self-play training interface.

`adversarial`: the client controls player 0 only. Player 1 is driven by a
scripted opponent inside the environment. Supported opponents are `random`,
`first_bid_then_call`, and `heuristic`. The deployment default is controlled by
`LIARSDICE_OPPONENT`; a reset can also select it explicitly with
`reset(..., opponent="heuristic")`. The heuristic opponent uses only its own
private dice and public bid history: it calls implausible bids and otherwise
prefers small raises supported by its own dice. Win rate against any scripted
opponent is a benchmark metric, not exploitability evidence.

## Exact exploitability grading

Exact evaluation lives in `evaluation/exact.py`. It builds a small C++ shared
library with the system compiler and calls it through `ctypes`; no pybind11,
CMake, or authors' compilation is needed. The Docker image precompiles this
library in a builder stage so exact evaluation is available inside the runtime
image without shipping a compiler.

```python
from liarsdice_openenv.evaluation.exact import exact_evaluate

print(exact_evaluate(faces=3))  # fast regression variant
print(exact_evaluate(faces=5))  # paper-scoped 2D5F uniform baseline
```

Passing no tables means the authors' all-zero/uniform-over-legal-actions
convention. CLI form:

```bash
python -m liarsdice_openenv.evaluation.evaluate_tables --faces 3
python -m liarsdice_openenv.evaluation.evaluate_tables \
  --faces 5 --strategy0 strat0.npy --strategy1 strat1.npy --output exact.json
```

Validated regression on the smaller 2D3F variant, matched to the authors'
supplementary fixture:

- `ev_player0 = 0.009259259259`
- `exploitability_player0 = 0.741157855253`
- `exploitability_player1 = 0.736834009802`

Measured 2D5F uniform baseline on this implementation:

- `ev_player0 = -0.014`
- `exploitability_player0 = 0.908314218741`
- `exploitability_player1 = 0.872881042917`
- mean exact exploitability `0.890597630829`
- about 3.8 s and 465 MB peak RSS on an Apple Silicon MacBook

Behavior tables use the authors' backend conventions: sorted private-dice
multisets, ascending bid-mask order, local available-action indexing, and call
after the legal bid actions. A 2D5F table has shape `(7,864,320, 25)` per
player. This is intentionally large because exact imperfect-information
evaluation is large; use memory-mapped `.npy` files for trained policies.
The exact evaluator assumes player 0 is the opening bidder, matching the
authors' exact traverser; episode-level alternation is a training-core fairness
mechanism and is separate from exact evaluation.

## Live Maritime deployment

A public deployment is available at:

```text
https://10e63038-5db9-418f-8aca-d498033ced9b.mtm.sh/
```

Validated on 2026-12-03: `/health` returns 200, `/reset` with seed 42 returns
private dice `[1, 1]` and 20 legal actions, `/step` accepts the first legal
bid, and a persistent `/ws` session completed a full 21-step terminal episode
with reward `1.0` and the expected terminal report. Use `/ws` (or the typed
OpenEnv client) for stateful rollouts: the plain HTTP `/reset` and `/step`
routes are per-request OpenEnv invocation endpoints, not a shared episode
store. Use a browser or curl user agent; Cloudflare may block bare Python HTTP
clients. The service auto-sleeps when idle and wakes on traffic.

## Task data and independent verifier

The dataset packaging adds a small explicit task split:

- `tasks/train.jsonl`: 200 adversarial-mode training tasks, seeds 0–199;
- `tasks/heldout.jsonl`: 20 disjoint adversarial-mode random-opponent held-out
  tasks, seeds 1000–1019;
- `tasks/train_curriculum.jsonl`: 64 mixed training tasks, 32 random-opponent
  and 32 heuristic-opponent instances;
- `tasks/heldout_heuristic.jsonl`: 20 disjoint adversarial-mode
  heuristic-opponent held-out tasks, seeds 1000–1019;
- `task_prompt.md`: the agent-facing task statement and constraints.

These tasks use `adversarial` mode so terminal reward is meaningful for a single
player-0 policy. Self-play mode remains available for symmetric RL training.

`evaluation/verify_episode_trace.py` is a deterministic replay verifier for
episode traces. It checks legality, terminality and claimed reward consistency
without trusting the server that produced the trace. A passing example is in
`tasks/example_trace.json` with expected output `tasks/example_verdict.json`.
The exact exploitability evaluator remains the stronger anti-reward-hacking
measurement for exported behavior tables.

`training/train_linear_policy.py` is the CPU-only post-training harness used
for the compliant lightweight model artifact. It trains a zero-initialised
13-feature linear softmax policy with REINFORCE on the packaged training
tasks, evaluates the zero-initialised base policy and trained policy on the
held-out tasks, and writes a deterministic replay verification example.

## Hackathon award-entry status

As of 2026-12-04, the environment packaging exists as a public Hugging Face
dataset:

<https://huggingface.co/datasets/Papajams/liarsdice-openenv>

It is tagged `rl-environment` and `openenv` and includes the task prompt,
training/held-out task files, OpenEnv server/Dockerfile, deterministic episode
replay verifier, and exact exploitability evaluator.

Three model artifacts are public:

1. <https://huggingface.co/Papajams/liarsdice-openenv-qwen35-lora> — the main
   post-trained artifact: a `Qwen/Qwen3.5-4B` LoRA adapter trained with Tinker
   `stable_reinforce` on the mixed random/heuristic curriculum. In independent
   held-out evaluation (20 tasks × 3 stochastic rollouts per policy), mean
   reward against the heuristic opponent improved from **-0.3333** for the base
   model to **+0.1667** for the trained adapter (paired Δ **+0.5000**,
   bootstrap 95% CI **[+0.2000, +0.8000]**; win rate 33.3% → 58.3%). Against
   the random opponent the base was already strong and the difference was small
   and uncertain (0.6000 → 0.6333). The model card includes exact training
   configuration, token counts, cost, rollout summaries, reward-hacking checks,
   and per-episode rows.
2. <https://huggingface.co/Papajams/liarsdice-openenv-linear-policy> — a small
   zero-initialised linear softmax policy post-trained on this OpenEnv
   implementation with REINFORCE. Its model card reports held-out mean reward
   improving from **0.335** (uniform base policy) to **0.965** over 20 held-out
   tasks × 20 stochastic rollouts. This remains useful as a tiny CPU-only
   baseline, but is superseded by the Qwen LoRA artifact as the primary
   post-trained model.
3. <https://huggingface.co/Papajams/vrpo-liarsdice2d5f-checkpoint> — the
   authors' bespoke MARVEL/VRPO checkpoint preservation artifact. It is
   scientifically relevant but was trained through the authors' implementation,
   not this OpenEnv server, so it is not the strict compliance artifact.

The RL-environment entry is therefore substantially stronger than the initial
lightweight entry: it now has a recognisable open-LLM LoRA artifact, a mixed
opponent curriculum, opponent-dependent evaluation, and explicit uncertainty.
It is still not evidence that deep VRPO itself was replicated, and it is not an
exploitability result. The next scientific upgrade is to evaluate against the
authors' MARVEL checkpoint or a stronger self-play opponent rather than only
scripted opponents.

## Client example

```python
from liarsdice_openenv import LiarsDiceAction, LiarsDiceEnv

with LiarsDiceEnv(base_url="http://localhost:8000").sync() as client:
    result = client.reset(seed=7, start_player=0)
    while not result.done:
        action = result.observation.legal_actions[0]
        result = client.step(LiarsDiceAction(**action))
    print(result.reward, result.observation.terminal_info)
```

## Run locally

In this repository, the environment directory is nested under the VRPO paper
directory. From `neurips/2605.19235-vrpo`:

```bash
PYTHONPATH=. python3 -m unittest discover -s liarsdice_openenv/tests -v
PYTHONPATH=. python3 liarsdice_openenv/scripts/smoke_episode.py
```

As a standalone OpenEnv package:

```bash
pip install -e .
uvicorn liarsdice_openenv.server.app:app --host 0.0.0.0 --port 8000
```

Validation performed with OpenEnv 0.16.0:

```bash
openenv validate --level static --skip-build
openenv validate --url http://127.0.0.1:8123 --level semantic
```

Static validation passed `static.manifest`; local URL validation passed all six
runtime/profile checks (`openapi_version_available`, `health_endpoint`,
`metadata_endpoint`, `schema_endpoint`, `mcp_endpoint`, and
`mode_endpoint_consistency`). After the 2026-12-04 no-seed redeploy, semantic
validation against the live Maritime URL again returned verdict **PASS**. A
21-step terminal self-play episode and an adversarial-mode reset were also
smoke-tested through the typed WebSocket client.

## Files

- `game.py` — pure-Python game rules, legal-action validation, seeds, payoffs
- `server/liarsdice_environment.py` — OpenEnv reset/step/state wrapper
- `server/app.py` — FastAPI application factory
- `client.py` / `models.py` — typed OpenEnv client and schemas
- `evaluation/exact.py` — exact exploitability evaluator wrapper/builder
- `evaluation/cpp/liarsdice_exact.cpp` — exact game-tree evaluator source
- `evaluation/evaluate_tables.py` — CLI for uniform or `.npy` behavior tables
- `training/train_linear_policy.py` — CPU-only REINFORCE post-training/eval harness
- `validation/runtime.json` — small OpenEnv runtime smoke plan
