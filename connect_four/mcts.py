"""Monte Carlo Tree Search with PUCT selection — AlphaZero-style.

The search is decoupled from position evaluation via an ``evaluator``
callable: ``evaluator(game) -> (priors, value)`` where ``priors`` is a
length-COLS array (masked to legal moves downstream) and ``value`` is in
[-1, 1] from the perspective of ``game.current_player``.

Milestone 1 uses :func:`rollout_evaluator` (uniform priors + one random
playout). The trained network later drops in as a different evaluator —
the search code does not change.
"""
from __future__ import annotations

import random
from typing import Callable

import numpy as np

from .engine import COLS, ConnectFour

Evaluator = Callable[[ConnectFour], tuple[np.ndarray, float]]


def rollout_evaluator(game: ConnectFour) -> tuple[np.ndarray, float]:
    """Uniform priors + a single uniformly-random playout for the value."""
    priors = np.full(COLS, 1.0 / COLS, dtype=np.float32)
    sim = game.clone()
    me = sim.current_player
    while not sim.done:
        sim.play(random.choice(sim.legal_moves()))
    v = sim.result()  # perspective of sim.current_player at the end
    if sim.current_player != me:
        v = -v
    return priors, float(v)


class Node:
    __slots__ = ("prior", "n", "w", "children")

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.n = 0
        self.w = 0.0
        self.children: dict[int, Node] = {}  # action -> child

    @property
    def q(self) -> float:
        return self.w / self.n if self.n else 0.0

    @property
    def expanded(self) -> bool:
        return bool(self.children)


class MCTS:
    def __init__(
        self,
        evaluator: Evaluator = rollout_evaluator,
        sims: int = 300,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.7,
        noise_frac: float = 0.0,  # >0 only during self-play training
    ) -> None:
        self.evaluator = evaluator
        self.sims = sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_frac = noise_frac

    # ------------------------------------------------------------ search --
    def search(self, game: ConnectFour) -> dict:
        """Run simulations from ``game``. Returns root statistics:

        ``visits``  – per-column visit counts (0 for illegal columns)
        ``policy``  – visits normalized to a distribution
        ``value``   – root Q from the current player's perspective
        ``best``    – most-visited column
        """
        if game.done:
            raise ValueError("cannot search a finished game")
        root = Node(prior=1.0)
        self._expand(root, game)
        if self.noise_frac > 0:
            self._add_root_noise(root)

        for _ in range(self.sims):
            self._simulate(root, game.clone())

        visits = np.zeros(COLS, dtype=np.int64)
        for a, child in root.children.items():
            visits[a] = child.n
        total = visits.sum()
        policy = visits / total if total else visits.astype(float)
        # Each node's Q is from the perspective of the player who moved INTO
        # it; the root's accumulated Q is therefore the OPPONENT's view.
        return {
            "visits": visits,
            "policy": policy,
            "value": -root.q,
            "best": int(np.argmax(visits)),
        }

    def play(self, game: ConnectFour, temperature: float = 0.0) -> tuple[int, dict]:
        """Search, then pick a move (greedy at T=0, sampled otherwise)."""
        stats = self.search(game)
        if temperature <= 0:
            return stats["best"], stats
        pi = stats["visits"] ** (1.0 / temperature)
        pi = pi / pi.sum()
        return int(np.random.choice(COLS, p=pi)), stats

    # -------------------------------------------------------- internals --
    def _simulate(self, root: Node, game: ConnectFour) -> None:
        node, path = root, [root]
        while node.expanded and not game.done:
            action, node = self._select(node)
            game.play(action)
            path.append(node)

        if game.done:
            v = game.result()  # perspective of the player to move at the leaf
        else:
            priors, v = self.evaluator(game)
            self._expand(node, game, priors)

        # v is from the leaf mover's perspective; each edge up the path was
        # taken by the previous (alternating) player, so flip at every level.
        for node in reversed(path):
            v = -v
            node.n += 1
            node.w += v

    def _select(self, node: Node) -> tuple[int, Node]:
        sqrt_n = (node.n or 1) ** 0.5
        best, best_score = None, -float("inf")
        for a, child in node.children.items():
            u = self.c_puct * child.prior * sqrt_n / (1 + child.n)
            # child.q is the value for the player who moves INTO the child,
            # i.e. the player choosing here — no sign flip needed.
            score = child.q + u
            if score > best_score:
                best, best_score = a, score
        return best, node.children[best]

    def _expand(self, node: Node, game: ConnectFour, priors: np.ndarray | None = None) -> None:
        legal = game.legal_moves()
        if priors is None:
            priors, _ = self.evaluator(game)
        masked = np.zeros(COLS, dtype=np.float64)
        masked[legal] = np.maximum(priors[legal], 1e-8)
        masked /= masked.sum()
        for a in legal:
            node.children[a] = Node(prior=float(masked[a]))

    def _add_root_noise(self, root: Node) -> None:
        actions = list(root.children)
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(actions))
        for a, eps in zip(actions, noise):
            child = root.children[a]
            child.prior = (1 - self.noise_frac) * child.prior + self.noise_frac * eps
