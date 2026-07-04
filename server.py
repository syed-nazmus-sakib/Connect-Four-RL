"""FastAPI server: serves the web UI and exposes the game engine over HTTP.

The engine stays the single source of truth for rules — the frontend never
computes game logic. When an AlphaZero agent exists, it plugs in here as an
extra endpoint (e.g. POST /api/games/{id}/ai-move) using the same engine.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from connect_four.engine import COLS, ConnectFour
from connect_four.mcts import MCTS

STATIC_DIR = Path(__file__).parent / "static"
RUN_DIR = Path(__file__).parent / "runs" / "current"
MAX_GAMES = 256  # in-memory cap; oldest games are evicted

app = FastAPI(title="Connect Four")
games: OrderedDict[str, ConnectFour] = OrderedDict()


class MoveIn(BaseModel):
    col: int = Field(ge=0, lt=COLS)


def _state(game: ConnectFour, gid: str, last: dict | None = None) -> dict:
    return {
        "id": gid,
        "board": game.board.tolist(),
        "current_player": game.current_player,
        "moves": game.moves,
        "done": game.done,
        "winner": game.winner,
        "win_line": game.win_line,
        "legal_moves": game.legal_moves(),
        "last_move": last,
    }


def _get(gid: str) -> ConnectFour:
    game = games.get(gid)
    if game is None:
        raise HTTPException(404, "game not found")
    return game


@app.post("/api/games")
def new_game() -> dict:
    gid = uuid.uuid4().hex[:12]
    games[gid] = ConnectFour()
    while len(games) > MAX_GAMES:
        games.popitem(last=False)
    return _state(games[gid], gid)


@app.get("/api/games/{gid}")
def get_game(gid: str) -> dict:
    return _state(_get(gid), gid)


@app.post("/api/games/{gid}/move")
def move(gid: str, body: MoveIn) -> dict:
    game = _get(gid)
    player = game.current_player
    try:
        row = game.play(body.col)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return _state(game, gid, last={"row": row, "col": body.col, "player": player})


class AIMoveIn(BaseModel):
    sims: int = Field(default=400, ge=10, le=5000)
    engine: str = Field(default="auto", pattern="^(auto|rollout|net)$")


_net_cache: dict = {"mtime": None, "evaluator": None, "meta": None}


def _net_evaluator():
    """Latest trained checkpoint as an MCTS evaluator (cached by mtime)."""
    ckpt = RUN_DIR / "latest.pt"
    if not ckpt.exists():
        return None, None
    mtime = ckpt.stat().st_mtime
    if _net_cache["mtime"] != mtime:
        import torch

        from connect_four.net import NetEvaluator, load_checkpoint  # lazy: torch is heavy

        model, meta = load_checkpoint(ckpt)
        # cpu: batch-1 inference on a small net is faster than MPS dispatch
        _net_cache.update(
            mtime=mtime,
            evaluator=NetEvaluator(model, torch.device("cpu")),
            meta=meta,
        )
    return _net_cache["evaluator"], _net_cache["meta"]


@app.post("/api/games/{gid}/ai-move")
def ai_move(gid: str, body: AIMoveIn | None = None) -> dict:
    """Search with MCTS, play the best move, and return the state plus the
    search's 'thinking': per-column visits and a win-confidence value.

    engine: 'rollout' = random-playout MCTS; 'net' = latest trained network;
    'auto' = net when a checkpoint exists, rollout otherwise."""
    game = _get(gid)
    if game.done:
        raise HTTPException(400, "game is over")
    body = body or AIMoveIn()

    evaluator, meta = (None, None)
    if body.engine in ("auto", "net"):
        evaluator, meta = _net_evaluator()
        if evaluator is None and body.engine == "net":
            raise HTTPException(409, "no trained checkpoint yet — run selfplay first")
    engine_used = "net" if evaluator else "rollout"

    player = game.current_player
    mcts = MCTS(evaluator, sims=body.sims) if evaluator else MCTS(sims=body.sims)
    col, stats = mcts.play(game)
    row = game.play(col)
    out = _state(game, gid, last={"row": row, "col": col, "player": player})
    out["ai"] = {
        "visits": stats["visits"].tolist(),
        "policy": [round(float(p), 4) for p in stats["policy"]],
        "value": round(float(stats["value"]), 4),  # AI's view: +1 = winning
        "sims": body.sims,
        "engine": engine_used,
        "iter": meta.get("iter") if meta else None,
    }
    return out


# ------------------------------------------------------ training dashboard --
@app.get("/api/train/status")
def train_status() -> dict:
    status = RUN_DIR / "status.json"
    if not status.exists():
        return {"phase": "no-run"}
    return json.loads(status.read_text())


@app.get("/api/train/events")
async def train_events():
    """SSE stream of training events. Backlog skips per-move events (bulky);
    everything arriving after connect streams through, including moves."""

    async def gen():
        path = RUN_DIR / "events.jsonl"
        offset = 0
        if path.exists():
            with open(path) as f:
                for line in f:
                    offset += len(line.encode())
                    t = json.loads(line).get("t")
                    if t not in ("move", "arena_game"):
                        yield f"data: {line.strip()}\n\n"
        yield 'data: {"t": "live"}\n\n'
        while True:
            if path.exists() and path.stat().st_size > offset:
                with open(path) as f:
                    f.seek(offset)
                    chunk = f.read()
                offset += len(chunk.encode())
                for line in chunk.splitlines():
                    if line.strip():
                        yield f"data: {line}\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.get("/train")
def train_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "train.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
