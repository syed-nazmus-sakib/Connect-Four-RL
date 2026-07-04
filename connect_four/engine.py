"""Pure Connect Four engine — no I/O, no framework dependencies.

Designed from the start to double as an RL environment for AlphaZero-style
training: canonical (current-player-relative) states, a cheap ``clone()``
for MCTS rollouts, a hashable transposition ``key()``, and a fixed-size
neural-network ``encode()``.

Board convention: ``board[row, col]`` with row 0 at the BOTTOM.
Players are ``1`` (moves first) and ``-1``.
"""
from __future__ import annotations

import numpy as np

ROWS = 6
COLS = 7
CONNECT = 4

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # → ↑ ↗ ↖


class ConnectFour:
    __slots__ = ("board", "current_player", "heights", "moves", "winner", "win_line")

    def __init__(self) -> None:
        self.board = np.zeros((ROWS, COLS), dtype=np.int8)
        self.current_player = 1
        self.heights = np.zeros(COLS, dtype=np.int8)  # next free row per column
        self.moves = 0
        self.winner = 0  # 1 or -1 once decided, 0 otherwise (incl. draw)
        self.win_line: list[tuple[int, int]] = []

    # ------------------------------------------------------------- rules --
    @property
    def done(self) -> bool:
        return self.winner != 0 or self.moves == ROWS * COLS

    def legal_moves(self) -> list[int]:
        if self.done:
            return []
        return [c for c in range(COLS) if self.heights[c] < ROWS]

    def play(self, col: int) -> int:
        """Drop a disc in ``col`` for the current player. Returns landing row."""
        if self.done:
            raise ValueError("game is over")
        if not 0 <= col < COLS:
            raise ValueError(f"column out of range: {col}")
        if self.heights[col] >= ROWS:
            raise ValueError(f"column {col} is full")

        row = int(self.heights[col])
        self.board[row, col] = self.current_player
        self.heights[col] += 1
        self.moves += 1
        self._check_win(row, col)
        self.current_player = -self.current_player
        return row

    def _check_win(self, row: int, col: int) -> None:
        p = self.board[row, col]
        for dr, dc in _DIRECTIONS:
            line = [(row, col)]
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < ROWS and 0 <= c < COLS and self.board[r, c] == p:
                    line.append((r, c))
                    r += sign * dr
                    c += sign * dc
            if len(line) >= CONNECT:
                self.winner = int(p)
                self.win_line = sorted(line)
                return

    # ---------------------------------------------------------- RL hooks --
    def clone(self) -> "ConnectFour":
        """Independent copy — cheap enough for MCTS tree expansion."""
        g = ConnectFour.__new__(ConnectFour)
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.heights = self.heights.copy()
        g.moves = self.moves
        g.winner = self.winner
        g.win_line = list(self.win_line)
        return g

    def canonical_board(self) -> np.ndarray:
        """Board from the current player's perspective (their discs are +1)."""
        return self.board * self.current_player

    def encode(self) -> np.ndarray:
        """(2, ROWS, COLS) float32 planes: [own discs, opponent discs]."""
        cb = self.canonical_board()
        return np.stack([(cb == 1), (cb == -1)]).astype(np.float32)

    def key(self) -> bytes:
        """Hashable transposition-table key for the canonical position."""
        return self.canonical_board().tobytes()

    def result(self) -> float | None:
        """Terminal value from the CURRENT player's perspective, else None.

        In Connect Four the player to move can never have just won, so a
        decided game is always -1 for the side to move; a draw is 0.
        """
        if not self.done:
            return None
        if self.winner == 0:
            return 0.0
        return 1.0 if self.winner == self.current_player else -1.0

    # ------------------------------------------------------------- debug --
    def __str__(self) -> str:
        glyphs = {0: "·", 1: "●", -1: "○"}
        rows = (
            " ".join(glyphs[int(v)] for v in self.board[r])
            for r in range(ROWS - 1, -1, -1)
        )
        return "\n".join(rows) + "\n" + " ".join(map(str, range(COLS)))
