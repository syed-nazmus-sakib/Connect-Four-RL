# Connect Four

Two-player Connect Four with a polished web UI and a pure-Python engine
designed from day one to become an AlphaZero-style RL environment.

![architecture](https://img.shields.io/badge/engine-python-blue) ![ui](https://img.shields.io/badge/ui-vanilla_js-yellow)

## Run

```bash
uv sync
uv run uvicorn server:app --reload
```

Open http://localhost:8000 — click a column (or press keys **1–7**) to drop a
disc. Player names are click-to-edit; scores persist in the browser.

## Train the AlphaZero agent

```bash
uv run python -m connect_four.selfplay            # defaults: 30 iters, ~15 min on CPU
```

Then open **http://localhost:8000/train** to watch it live:

- **Live self-play** — the current game, move by move, with the search's
  per-column visit bars and the mover's value estimate
- **Raw intuition** — the net's no-search policy on the empty board;
  watch it discover the center
- **Training loss** — policy CE + value MSE per SGD step
- **Getting smarter** — arena win-rate vs the fixed rollout-MCTS baseline
  after every iteration

Once a checkpoint exists (`runs/current/latest.pt`), the game's 🤖 vs AI mode
automatically plays the trained network (`ai-move` engine `auto`); pass
`{"engine": "rollout"}` to fight the old baseline bot instead.

Useful flags: `--sims` (search depth per move), `--games-per-iter`,
`--iters`, `--device cpu|mps|cuda` (CPU is fastest for this net size).

## Tests

```bash
uv run pytest
```

## Architecture

| Layer | File | Role |
|---|---|---|
| Engine | `connect_four/engine.py` | Single source of truth for rules. Zero deps beyond numpy. |
| Server | `server.py` | FastAPI: game sessions over REST, serves the UI. |
| UI | `static/` | Vanilla JS/CSS. Never computes rules — every move round-trips the engine. |

## AlphaZero roadmap

The engine already exposes the hooks self-play training needs:

- `clone()` — cheap copies for MCTS tree expansion
- `canonical_board()` / `encode()` — `(2, 6, 7)` float32 planes from the
  current player's perspective (symmetric value/policy targets)
- `key()` — hashable canonical state for transposition tables
- `result()` — terminal value from the side-to-move's perspective
- `legal_moves()` — action masking for the policy head

Progress:

1. ✅ `connect_four/mcts.py` — PUCT search with a pluggable `evaluator`;
   currently `rollout_evaluator` (uniform priors + random playout). The
   trained network later drops in as a different evaluator — search code
   is unchanged.
2. ✅ `POST /api/games/{id}/ai-move` — plays the MCTS bot and returns its
   "thinking": per-column visit shares + win-confidence value, rendered
   live in the UI (🤖 vs AI mode).
3. ✅ `connect_four/net.py` — small ResNet (policy + value heads) in PyTorch,
   plus `NetEvaluator` adapting it to the MCTS evaluator interface.
4. ✅ `connect_four/selfplay.py` — self-play → replay buffer (with mirror
   augmentation) → SGD → arena eval, streaming every event to the live
   dashboard at `/train`.
