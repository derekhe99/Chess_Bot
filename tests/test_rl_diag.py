"""Step 21 checks for eval/rl_diag.py.

What they prove:
- teacher_check returns agreement shares in [0, 1] for every move picker and a non-negative KL,
  and needs one Stockfish move per board.
- endings / selfplay_endings count draws and repetitions correctly.

    python -m pytest tests/test_rl_diag.py -v
"""
import chess
import pytest
import torch

from eval.rl_diag import endings, selfplay_endings, teacher_check
from model.az_net import AZEvaluator, AZNet, NetConfig
from search.mcts import MCTSConfig


def test_teacher_check_on_cpu():
    torch.manual_seed(0)
    ev = AZEvaluator(AZNet(NetConfig(blocks=1, channels=8)).eval(), "cpu")
    boards = [chess.Board(), chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")]
    out = teacher_check(ev, boards, ["e2e4", "f1b5"], MCTSConfig(), noisy_sims=4, clean_sims=(2, 6), chunk=1)
    assert out["positions"] == 2
    for k in ("raw_top1", "noisy4_top1", "search2_top1", "search6_top1"):
        assert 0.0 <= out[k] <= 1.0
    assert out["kl_noisy4_vs_prior"] >= 0.0
    with pytest.raises(ValueError):
        teacher_check(ev, boards, ["e2e4"], MCTSConfig())


def test_endings_counts():
    games = [{"white_score": 0.5, "termination": "threefold_repetition"},
             {"white_score": 1.0, "termination": "checkmate"},
             {"white_score": "0.5", "termination": "fifty_moves"}, {"white_score": 0.0, "termination": "checkmate"}]
    assert endings(games) == {"games": 4, "draw_share": 0.5, "repetition_share": 0.25}
    rows = [{"games": "10", "draws": "2", "ends_repetition": "1"}, {"games": "10", "draws": "6", "ends_repetition": "4"}]
    out = selfplay_endings(rows, first=1, last=1)
    assert out["first"]["draw_share"] == 0.2 and out["last"]["repetition_share"] == 0.4
