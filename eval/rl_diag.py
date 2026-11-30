"""Step 21: RL diagnostics -- why does every CNN RL run end near ~710 (plan v5 Step 21)?

Intent: before claiming the AlphaZero recipe drives any start to a fixed level, check what the
loop actually teaches. Two measurements, both on positions Stockfish labeled (the fixed
validation split), so "better" has a fixed meaning:

- teacher_check -- for one network: how often each move picker agrees with Stockfish's best move:
  the raw policy (the student), the NOISY 50-simulation visit distribution (the training target:
  Dirichlet noise at the root, as in self-play), and noise-free searches at several budgets; plus
  how far the noisy target is from the network's own prior (KL, nats). If the target agrees with
  Stockfish less than the raw policy, the teacher is weaker than the student and training on it
  pulls the network down; if KL is ~0, the target teaches nothing new.
- endings -- draw and repetition shares of a set of games (self-play rounds or panel games), for
  the self-play-equilibrium check.

The Stockfish-validation scores of each checkpoint use train/cnn_sft.validate directly (notebook 17).
"""
from __future__ import annotations

import dataclasses
import math

import chess
import numpy as np

from search.mcts import MCTSConfig, run_search, visit_distribution


def _argmax(d: dict[str, float]) -> str:
    return max(d, key=d.get)


def teacher_check(evaluator, boards: list[chess.Board], sf_moves: list[str], mcts_cfg: MCTSConfig, *,
                  noisy_sims: int = 50, clean_sims: tuple[int, ...] = (50, 200, 800), chunk: int = 100,
                  seed: int = 0) -> dict:
    """Agreement with Stockfish's best move (share of positions) per move picker, plus mean KL(noisy target || prior).

    evaluator -- e.g. model.az_net.AZEvaluator; boards -- unfinished positions; sf_moves -- Stockfish's move for each.
    Returns {"positions", "raw_top1", "noisy{n}_top1", "kl_noisy{n}_vs_prior", "search{n}_top1" for each clean budget}.
    """
    if len(boards) != len(sf_moves):
        raise ValueError("one Stockfish move per board")
    rng = np.random.default_rng(seed)
    hits = {"raw": 0, f"noisy{noisy_sims}": 0, **{f"search{s}": 0 for s in clean_sims}}
    kl_sum = 0.0
    for i in range(0, len(boards), chunk):
        bs, ms = boards[i:i + chunk], sf_moves[i:i + chunk]
        priors = [p for p, _ in evaluator.evaluate(bs)]
        hits["raw"] += sum(_argmax(p) == m for p, m in zip(priors, ms))
        noisy = run_search(bs, evaluator, dataclasses.replace(mcts_cfg, simulations=noisy_sims), add_noise=True, rng=rng)
        for root, p, m in zip(noisy, priors, ms):
            v = visit_distribution(root)
            hits[f"noisy{noisy_sims}"] += _argmax(v) == m
            kl_sum += sum(q * math.log(q / max(p.get(mv, 0.0), 1e-9)) for mv, q in v.items() if q > 0)
        for s in clean_sims:
            roots = run_search(bs, evaluator, dataclasses.replace(mcts_cfg, simulations=s), add_noise=False)
            hits[f"search{s}"] += sum(_argmax(visit_distribution(r)) == m for r, m in zip(roots, ms))
    n = max(len(boards), 1)
    out = {"positions": len(boards), **{f"{k}_top1": round(v / n, 4) for k, v in hits.items()}}
    out[f"kl_noisy{noisy_sims}_vs_prior"] = round(kl_sum / n, 4)
    return out


def endings(games: list[dict]) -> dict:
    """Draw and repetition shares of games given as dicts with ``white_score`` and ``termination``."""
    n = len(games)
    if not n:
        return {"games": 0}
    draws = sum(float(g["white_score"]) == 0.5 for g in games)
    rep = sum("repetition" in str(g["termination"]) for g in games)
    return {"games": n, "draw_share": round(draws / n, 3), "repetition_share": round(rep / n, 3)}


def selfplay_endings(log_rows: list[dict], first: int = 20, last: int = 20) -> dict:
    """Draw and repetition shares of a run's self-play, from its az_log.csv rows: first vs. last rounds."""
    def part(rows):
        g = sum(int(r["games"]) for r in rows)
        return {"rounds": len(rows), "games": g,
                "draw_share": round(sum(int(r["draws"]) for r in rows) / max(g, 1), 3),
                "repetition_share": round(sum(int(r.get("ends_repetition") or 0) for r in rows) / max(g, 1), 3)}
    return {"first": part(log_rows[:first]), "last": part(log_rows[-last:])}
