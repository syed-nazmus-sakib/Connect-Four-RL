"""AlphaZero training loop: self-play → replay buffer → SGD → arena eval.

Every notable moment is appended as a JSON line to ``<run_dir>/events.jsonl``
(and summarized in ``<run_dir>/status.json``) so the web dashboard at
``/train`` can stream training live.

Run:  uv run python -m connect_four.selfplay [--iters 50 --games 24 ...]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .engine import COLS, ConnectFour
from .mcts import MCTS, rollout_evaluator
from .net import AZNet, NetEvaluator, pick_device, save_checkpoint


@dataclass
class Config:
    iters: int = 50
    games_per_iter: int = 24
    sims: int = 128              # MCTS sims per self-play move
    temp_moves: int = 8          # sample moves (T=1) for this many plies, then greedy
    noise_frac: float = 0.25     # Dirichlet noise at self-play roots
    buffer_size: int = 60_000
    batch_size: int = 128
    train_steps: int = 200       # SGD steps per iteration
    lr: float = 1e-3
    weight_decay: float = 1e-4
    channels: int = 64
    blocks: int = 4
    eval_games: int = 20         # arena games vs the rollout-MCTS baseline
    eval_sims: int = 128         # net's sims in arena
    baseline_sims: int = 200     # baseline rollout-MCTS sims in arena
    # batch-1 inference dominates self-play; on a tiny net CPU beats MPS ~6x.
    # "auto" (mps/cuda) pays off only for much bigger nets or batched MCTS.
    device: str = "cpu"
    run_dir: str = "runs/current"
    seed: int = 0


# ---------------------------------------------------------------- events --
class EventLog:
    def __init__(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = run_dir / "events.jsonl"
        self.status_path = run_dir / "status.json"
        self._f = open(self.events_path, "a", buffering=1)  # line-buffered
        self.status: dict = {}

    def emit(self, t: str, **kw) -> None:
        self._f.write(json.dumps({"t": t, "ts": round(time.time(), 2), **kw}) + "\n")

    def set_status(self, **kw) -> None:
        self.status.update(kw)
        self.status_path.write_text(json.dumps(self.status))


# ---------------------------------------------------------------- buffer --
class ReplayBuffer:
    def __init__(self, size: int) -> None:
        self.data: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=size)

    def add_game(self, examples) -> None:
        self.data.extend(examples)

    def sample(self, n: int):
        batch = random.sample(self.data, min(n, len(self.data)))
        s, pi, z = zip(*batch)
        return (
            torch.from_numpy(np.stack(s)),
            torch.from_numpy(np.stack(pi)).float(),
            torch.tensor(z, dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.data)


# -------------------------------------------------------------- self-play --
def self_play_game(mcts: MCTS, cfg: Config, log: EventLog, it: int, gi: int):
    """Play one self-play game; returns training examples (with mirror aug)."""
    g = ConnectFour()
    seen: list[tuple[np.ndarray, np.ndarray, int]] = []
    while not g.done:
        temp = 1.0 if g.moves < cfg.temp_moves else 0.0
        col, stats = mcts.play(g, temperature=temp)
        seen.append((g.encode(), stats["policy"].astype(np.float32), g.current_player))
        log.emit(
            "move", iter=it, game=gi, ply=g.moves,
            board=g.board.tolist(), col=col, player=g.current_player,
            visits=stats["visits"].tolist(), value=round(float(stats["value"]), 3),
        )
        g.play(col)
    log.emit("game_end", iter=it, game=gi, winner=g.winner, plies=g.moves,
             board=g.board.tolist(), win_line=g.win_line)

    examples = []
    for state, pi, player in seen:
        z = float(g.winner * player)  # outcome from that position's mover
        examples.append((state, pi, z))
        # horizontal mirror — Connect Four is left/right symmetric
        examples.append((state[:, :, ::-1].copy(), pi[::-1].copy(), z))
    return examples


# ---------------------------------------------------------------- training --
def train_epoch(model, opt, buf: ReplayBuffer, cfg: Config, device, log: EventLog, it: int):
    model.train()
    for step in range(cfg.train_steps):
        s, pi, z = buf.sample(cfg.batch_size)
        s, pi, z = s.to(device), pi.to(device), z.to(device)
        logits, v = model(s)
        policy_loss = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        value_loss = F.mse_loss(v, z)
        loss = policy_loss + value_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == cfg.train_steps - 1:
            log.emit("train", iter=it, step=step,
                     policy_loss=round(policy_loss.item(), 4),
                     value_loss=round(value_loss.item(), 4))
    model.eval()


# ------------------------------------------------------------------ arena --
def arena(model, cfg: Config, device, log: EventLog, it: int) -> float:
    """Net-MCTS vs rollout-MCTS baseline; returns net's win rate (draw=½)."""
    net_mcts = MCTS(NetEvaluator(model, device), sims=cfg.eval_sims)
    base_mcts = MCTS(rollout_evaluator, sims=cfg.baseline_sims)
    score = 0.0
    for k in range(cfg.eval_games):
        net_is_p1 = k % 2 == 0
        g = ConnectFour()
        while not g.done:
            mine = (g.current_player == 1) == net_is_p1
            col, _ = (net_mcts if mine else base_mcts).play(g)
            g.play(col)
        net_player = 1 if net_is_p1 else -1
        score += 1.0 if g.winner == net_player else (0.5 if g.winner == 0 else 0.0)
        log.emit("arena_game", iter=it, game=k, net_player=net_player, winner=g.winner)
    winrate = score / cfg.eval_games
    log.emit("eval", iter=it, winrate=round(winrate, 3), games=cfg.eval_games)
    return winrate


def probe(model, device, log: EventLog, it: int) -> None:
    """Raw network intuition (no search) on the empty board — watch it sharpen."""
    g = ConnectFour()
    x = torch.from_numpy(g.encode()).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, v = model(x)
    log.emit("probe", iter=it,
             policy=[round(float(p), 4) for p in F.softmax(logits[0], dim=0)],
             value=round(float(v.item()), 4))


# ------------------------------------------------------------------- main --
def main(cfg: Config) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = pick_device() if cfg.device == "auto" else torch.device(cfg.device)
    run_dir = Path(cfg.run_dir)
    log = EventLog(run_dir)
    model = AZNet(cfg.channels, cfg.blocks).to(device).eval()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    buf = ReplayBuffer(cfg.buffer_size)

    log.emit("run_start", config=asdict(cfg), device=str(device))
    log.set_status(phase="starting", iter=0, buffer=0, device=str(device),
                   config=asdict(cfg), started=time.time(), winrate_history=[])

    probe(model, device, log, it=0)
    for it in range(1, cfg.iters + 1):
        log.emit("iter_start", iter=it, buffer=len(buf))

        # 1) self-play with the current net
        log.set_status(phase="self-play", iter=it, buffer=len(buf))
        evaluator = NetEvaluator(model, device)
        mcts = MCTS(evaluator, sims=cfg.sims, noise_frac=cfg.noise_frac)
        for gi in range(cfg.games_per_iter):
            buf.add_game(self_play_game(mcts, cfg, log, it, gi))
            log.set_status(phase="self-play", iter=it, game=gi + 1, buffer=len(buf))

        # 2) train on the buffer
        log.set_status(phase="training", iter=it, buffer=len(buf))
        train_epoch(model, opt, buf, cfg, device, log, it)

        # 3) how smart is it now?
        probe(model, device, log, it)
        log.set_status(phase="arena", iter=it, buffer=len(buf))
        winrate = arena(model, cfg, device, log, it)
        hist = log.status.get("winrate_history", [])
        hist.append({"iter": it, "winrate": winrate})
        log.set_status(winrate_history=hist)

        # 4) checkpoint
        save_checkpoint(model, run_dir / "latest.pt",
                        iter=it, channels=cfg.channels, blocks=cfg.blocks,
                        winrate=winrate)
        log.emit("checkpoint", iter=it, path=str(run_dir / "latest.pt"), winrate=winrate)

    log.set_status(phase="done")
    log.emit("run_end")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in Config.__dataclass_fields__.values():
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            p.add_argument(flag, action="store_true")
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    args = p.parse_args()
    main(Config(**vars(args)))
