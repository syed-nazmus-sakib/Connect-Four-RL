import numpy as np
import pytest

from connect_four.engine import COLS, ROWS, ConnectFour


def play_seq(cols):
    g = ConnectFour()
    for c in cols:
        g.play(c)
    return g


def test_initial_state():
    g = ConnectFour()
    assert not g.done
    assert g.current_player == 1
    assert g.legal_moves() == list(range(COLS))
    assert g.board.shape == (ROWS, COLS)


def test_horizontal_win():
    # P1: 0,1,2,3  P2: 0,1,2
    g = play_seq([0, 0, 1, 1, 2, 2, 3])
    assert g.done and g.winner == 1
    assert set(g.win_line) == {(0, 0), (0, 1), (0, 2), (0, 3)}


def test_vertical_win():
    g = play_seq([2, 3, 2, 3, 2, 3, 2])
    assert g.winner == 1
    assert set(g.win_line) == {(0, 2), (1, 2), (2, 2), (3, 2)}


def test_diagonal_win():
    # build ↗ diagonal for P1 at cols 0..3
    g = play_seq([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3])
    assert g.winner == 1
    assert set(g.win_line) == {(0, 0), (1, 1), (2, 2), (3, 3)}


def test_column_full_raises():
    g = play_seq([0] * ROWS)
    with pytest.raises(ValueError, match="full"):
        g.play(0)
    assert 0 not in g.legal_moves()


def test_play_after_win_raises():
    g = play_seq([0, 0, 1, 1, 2, 2, 3])
    with pytest.raises(ValueError, match="over"):
        g.play(4)
    assert g.legal_moves() == []


def test_draw():
    # column order that fills the board with no four-in-a-row
    pattern = [0, 1, 2, 4, 3, 5, 6]
    g = ConnectFour()
    for _ in range(ROWS):
        for c in pattern:
            if not g.done:
                g.play(c)
    assert g.done
    assert g.moves == ROWS * COLS
    assert g.winner == 0
    assert g.result() == 0.0


def test_result_is_loss_for_side_to_move():
    g = play_seq([0, 0, 1, 1, 2, 2, 3])  # P1 just won, P2 to move
    assert g.result() == -1.0
    assert g.current_player == -1


def test_clone_is_independent():
    g = play_seq([3, 3, 4])
    c = g.clone()
    c.play(5)
    assert g.moves == 3 and c.moves == 4
    assert not np.array_equal(g.board, c.board)


def test_canonical_and_encode():
    g = play_seq([3])  # one red disc, gold to move
    cb = g.canonical_board()
    assert cb[0, 3] == -1  # opponent's disc from gold's perspective
    enc = g.encode()
    assert enc.shape == (2, ROWS, COLS)
    assert enc.dtype == np.float32
    assert enc[1, 0, 3] == 1.0 and enc[0].sum() == 0.0


def test_key_changes_with_player():
    g1 = play_seq([3])
    g2 = play_seq([3])
    assert g1.key() == g2.key()
    g2.play(3)
    assert g1.key() != g2.key()
