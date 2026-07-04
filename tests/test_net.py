import numpy as np
import torch

from connect_four.engine import COLS, ConnectFour
from connect_four.mcts import MCTS
from connect_four.net import AZNet, NetEvaluator


def test_forward_shapes():
    net = AZNet(channels=16, blocks=1)
    x = torch.randn(5, 2, 6, 7)
    logits, v = net(x)
    assert logits.shape == (5, COLS)
    assert v.shape == (5, 1)
    assert (v.abs() <= 1).all()


def test_evaluator_interface():
    ev = NetEvaluator(AZNet(16, 1), device=torch.device("cpu"))
    g = ConnectFour()
    priors, value = ev(g)
    assert priors.shape == (COLS,)
    assert abs(priors.sum() - 1.0) < 1e-5
    assert -1.0 <= value <= 1.0
    # cache hit returns identical object
    assert ev(g) is not None and g.key() in ev.cache


def test_mcts_with_net_evaluator_plays_legal():
    ev = NetEvaluator(AZNet(16, 1), device=torch.device("cpu"))
    g = ConnectFour()
    for c in [0] * 6:  # fill column 0
        g.play(c)
    col, stats = MCTS(ev, sims=30).play(g)
    assert col != 0
    assert stats["visits"][0] == 0


def test_untrained_net_mcts_still_takes_win_in_one():
    # terminal backups dominate even a random network
    ev = NetEvaluator(AZNet(16, 1), device=torch.device("cpu"))
    g = ConnectFour()
    for c in [0, 6, 1, 6, 2, 5]:
        g.play(c)
    col, _ = MCTS(ev, sims=200).play(g)
    assert col == 3
