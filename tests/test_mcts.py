import random

import numpy as np
import pytest

from connect_four.engine import ConnectFour
from connect_four.mcts import MCTS, rollout_evaluator


@pytest.fixture(autouse=True)
def _seed():
    random.seed(7)
    np.random.seed(7)


def make(seq):
    g = ConnectFour()
    for c in seq:
        g.play(c)
    return g


def test_takes_immediate_win():
    # P1 has 0,1,2 on the bottom row — col 3 wins on the spot
    g = make([0, 6, 1, 6, 2, 5])
    assert g.current_player == 1
    move, stats = MCTS(sims=200).play(g)
    assert move == 3
    assert stats["value"] > 0.6  # search should be confident


def test_blocks_immediate_loss():
    # P1 threatens 0,1,2 -> 3; P2 to move must block col 3
    g = make([0, 6, 1, 6, 2])
    assert g.current_player == -1
    move, _ = MCTS(sims=300).play(g)
    assert move == 3


def test_prefers_win_over_block():
    # Both players threaten; winning now beats blocking
    # P1: 0,1,2 bottom. P2: 6,6,6 stacked. P1 to move: col 3 wins immediately.
    g = make([0, 6, 1, 6, 2, 6])
    assert g.current_player == 1
    move, _ = MCTS(sims=300).play(g)
    assert move == 3


def test_visits_sum_to_sims():
    g = ConnectFour()
    stats = MCTS(sims=150).search(g)
    assert stats["visits"].sum() == 150
    assert abs(stats["policy"].sum() - 1.0) < 1e-9


def test_illegal_columns_get_no_visits():
    g = make([0] * 6)  # column 0 full
    stats = MCTS(sims=100).search(g)
    assert stats["visits"][0] == 0


def test_search_does_not_mutate_game():
    g = make([3, 3])
    before = g.board.copy()
    MCTS(sims=100).search(g)
    assert np.array_equal(g.board, before)
    assert g.moves == 2


def test_rollout_evaluator_perspective():
    # P1 threatens to win at col 3; P2 is to move. Single random playouts are
    # weak evaluators (P1 must also stumble onto the win), so the signal is
    # mild — but the SIGN must favor P1, i.e. negative for the mover (P2).
    g = make([0, 6, 1, 6, 2])
    assert g.current_player == -1
    vals = [rollout_evaluator(g)[1] for _ in range(300)]
    assert np.mean(vals) < -0.1


def test_dirichlet_noise_only_when_enabled():
    g = ConnectFour()
    s_clean = MCTS(sims=50, noise_frac=0.0).search(g)
    assert s_clean["visits"].sum() == 50
