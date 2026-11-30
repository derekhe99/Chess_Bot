# CLAUDE.md — Chess_Bot

## Source docs: the why and the what

Both are imported so they're in context every session.

**Framing** (the *why*: research question, arms, metrics, and the review notes behind
each decision):

@docs/framing.md

**Implementation plan** (the *what* and *how*: the spec for scope, design, and
execution order):

@docs/implementation_plan_v5.md

`docs/jobs_to_be_done.md` is a third view of the same plan (what each step delivers);
regenerate it when the plan changes.

Precedence: the plan beats the framing (it was written later and incorporates the
review notes). This file beats both for implementation details and for decisions made
after the plan was written.

Rules:

- **80/20, MVP.** Track only the few numbers the Step 11 slides need, in as few files
  as possible. Every metric, log, or rigor step has to feed a Step 11 output, or it
  doesn't get built.
- **Before any change**, check it against the plan: which Step it belongs to, whether it
  respects the locked decisions (plan Sec 0), and whether that Step's prerequisites and
  gates are met (plan Sec 4). Don't build ahead of the current Step without asking. Also
  check it serves the framing: which question or metric it supports.
- **Deviations and open items are discussed first.** Any change that departs from the
  plan, adds scope, skips a gate, or settles an open item: stop, flag it to Derek with
  options and trade-offs, and align with him. Don't decide unilaterally.
- **Order after aligning**: update the current plan, `docs/implementation_plan_v5.md`
  (and the Status section below), first, then write the code. Small updates edit the
  current version in place; a new version only when Derek says so, with the old one
  archived outside the repo in `ChessAI/archive/`.
- Cowork mirrors the plan, the framing, and the JTBD view in its Project docs. After
  editing any of them, remind Derek so the Cowork copy gets re-synced.

## Working with Derek

- Research project, and Derek is learning as he goes: explain the *why* from first
  principles, keep it concise, no filler.
- **Derek runs git himself.** Suggest exact commands (`git commit -m "..."`); don't
  commit, push, or rewrite history unless he explicitly asks.

## Status

- Steps 0–4 — done (Colab). Engine, eval harness, 50k-position Lichess `2013-06` dataset
  (Stockfish labeling 0.99 CPU-h), LLM policy wrapper (Qwen3-0.6B, LoRA, value head,
  masked/unmasked, structured/FEN).
- Step 5 — done (Colab, L4). SFT, structured + masked, full 44,982-position train split,
  stopped at step 25,000 = 7.69 GPU-h (run `structured_masked_nall_e10_s0`). Frozen
  reference set: `sf_1320` = 1320 (pin), `sf_1500` = 1580, `sf_1700` = 1731, `random` =
  525, `greedy` = 641, `step_20000` = 719 (CIs ~±80-125). Gate met.
- Step 6 — done (Oct 17): move to RunPod + the single results file. Gate met: `results.csv`
  has 10 rows (pin, 5 references, 4 SFT checkpoints on an L4 pod). Elo (CI), 60 games each:
  5k = 655 (621–689), 10k = 689 (655–722), 15k = 706 (664–748), 25k = 681 (638–714);
  train GPU-h 1.54 / 3.08 / 4.61 / 7.69; ~0.09 s/move; illegal rate 0.
  - Oct 17: Network volume `chess-ai` (EU-RO-1, 30 GB) mounted at `/workspace`; budget-cap watchdog in `docs/runpod_runbook.md`.
  - Focus (Oct 17, plan v4 update): structured + masked only. SFT vs. self-play RL, then LLM +
    MCTS (planned after AlphaZero). The 2x2 sweep (Step 8) is deferred; `max_gpu_hours_per_arm`
    is decided later.
- Step 7 — code written Oct 17 (branch `step-7-llm-rl`): `search/selfplay.py` (pluggable
  move picker, one game at a time), `train/llm_rl.py` (REINFORCE, value-head baseline, KL to
  the SFT model, resumable, `rl_log.csv`), `configs/llm_rl.yaml` (provisional defaults),
  `04_train_llm_rl.ipynb`. Warm-starts from SFT step 25,000. Step 6 merged in.
  - Run 1 (Oct 18, defaults): 20 rounds, 10.47 RL GPU-h (18.16 total), stopped by the cap.
    Healthy (entropy ~1.9, KL ~0.04) but flat: r5 647, r10 714, r15 681, r20 689 vs. SFT 25k
    681 (H0). ~67% draws and a value head at chance, so little signal. Gate met (stable, flat).
  - Run 2 (Oct 18, plan Step 7): Stockfish scores non-checkmate endings (repetition, 50-move,
    cap), nothing else changed; `tag: sfend`. Added: run-name `tag`, game-ending counts in
    `rl_log.csv`, `eval/plots.py` (Elo vs. compute, saved by notebooks 02 and 04).
  - Run 2 first rounds (Oct 20): draws are mostly insufficient material and stalemate (not
    re-scored), so only ~5% of games get a new reward. Result: 20 rounds, 18.09 total GPU-h;
    Elo r5 689, r10 655, r15 689, r20 664 vs. SFT 681: flat (H0), like run 1.
  - Run 3 (Oct 20, plan Step 7): curriculum, rounds 1-10 at a 120-ply cap scored by Stockfish,
    then 300 plies with run 2's scoring; `tag: curric120`. Launched Oct 20 after run 2 (don't
    `git pull` on the pod while a run is going). Rounds 1-12 (plan Step 7): far more games
    re-scored, value loss below ln 2 for the first time, checkmates up at round 12. Result (Oct 21):
    23 rounds, 18.05 total GPU-h; Elo r5 697, r10 706, r15 647, r20 655 vs. SFT 681: flat (H0),
    like runs 1-2. Stockfish-as-critic was rejected (too SFT-like).
  - Branch per run (Derek, Oct 20): each RL run's code lives on its own branch so its results
    can be reproduced: `step-7-llm-rl` = run 2 (`0091940`), `step-7-run3-curric` = run 3.
    Older run folders still resume with newer code (`ADDED_SETTINGS` in `train/llm_rl.py`).
  - Merge (Oct 21, Derek's call): Step 7 merges into `main` before run 3's evals (gate met by
    runs 1-2). Run code tagged `run1-default` (`608e187`), `run2-sfend` (`0091940`),
    `run3-curric` (`04e245a`). No stop rules for now; reruns decided per run.
  - Run 4 (Oct 25, Derek's call, a 4th run): run 3's config with learning rate 5e-5 (5x), the
    only change; `tag: curric120_lr5x`, branch `step-7-run4-lr5x` from `main`, tagged
    `run4-lr5x`. Result (Oct 31): Elo r5 689, r10 697, r15 697, r20 681 (16.56 total GPU-h) vs.
    SFT 681: flat (H0). All 16 RL checkpoints (runs 1-4) sit at 647-714. Merged into `main`
    Oct 31 (with Step 9).
- Step 9 — done (Oct 31). AlphaZero (`search/mcts.py`, flipping, `model/az_net.py`,
  `train/az_train.py`, notebook 05, runbook section F; 50 simulations per move, search is
  CPU-bound on the ~5-CPU pod). Stage 1 (`az_b6c64_s0`, 53 rounds, 9.16 GPU-h, code tag
  `az-stage1`): r5 653, r20 716, r40 722, r53 729, level with the best LLM checkpoints; it
  rarely loses but rarely converts. No-search evals: the network alone 567 -> 641, so search
  adds ~+90 Elo at every checkpoint. Full detail in the archived plan v4.
- Plan v5 (Oct 31) — current plan. Scale imitation for both architectures (CNN SFT, a new
  arm, and LLM SFT on a 500k dataset), measure play-time search on each, keep AlphaZero as
  the teacher-free comparison. Step numbers are labels, not the running order (plan Sec 4).
  - Running order (Sec 4 / 4.1): Step 13's code prep first (small), so the 500k labeling runs
    on a CPU-only pod while Step 12 (eval v2: `results/games.csv`, W/D/L, `eval/agents.py`
    search switch, head-to-head) is built; then Step 12's 10 headline re-evals and first
    head-to-head, LLM SFT 25k with 16-simulation search (Step 15), CNN SFT on 50k (Step 14);
    then 500k training (Step 14) and search on those models (Step 15); Step 11 last.
  - Step 16 (AlphaZero stage 2) — done (Nov 1): 109 rounds, 18.04 GPU-h. With search r55 697,
    r75 769, r90 769, r109 798 (highest in the project); no search 647-666 (flat). Search adds
    ~+130 by r109 (vs ~+90 at stage 1). r109 replaces r53 in the head-to-head.
  - Step 12 (a)-(b) built Nov 1 (branch `step-12-eval-v2`): `results/games.csv` (one row per
    eval game, written by `ResultsTable.log_model`/`save`, replaced with its row) and
    wins/draws/losses + dataset_size columns. Derek: rate the 500k SFT checkpoints next (Step 12
    merged into Step 14 for that), then Step 12 (c)-(e).
  - Step 13 (Derek, Oct 31): 500k sampled fresh with the same rules (not nested), keeping the
    50k's validation set (its games and positions excluded from the 500k); reads `2013-06`
    then later months until full; records each game's result and ending and reports near-win
    shares before any enrichment (option A); labeled on one many-core CPU-only pod with its
    own repo clone. Branch `step-13-data-scale`. Labeled Oct 31: `sft_scaled_d12_n500000`,
    500,000 positions, 3.10 CPU-h (13.7 min on 16 vCPU); gate met. Near-wins 32.5% of positions
    (endgames 54%), simple endings 4.1%: no enrichment now (revisit with Step 12's draw types).
  - Step 14, LLM SFT on 500k (Derek, Nov 1): Step 5 recipe, 2 passes (~19 GPU-h cap),
    fixed 50k validation (`val_from`), `configs/sft_500k.yaml`, notebook 02 with
    `SFT_CONFIG` / `RUN_TRAINING` / `RUN_EVAL` from the shell, own L4 pod + clone
    (`/workspace/Chess_Bot_sft`, runbook H). Launched Nov 1; val move loss 2.59 at step 30k
    (Step 5's best: 2.84). Evals: 10k, 20k, 30k first (greedy, step_20000, sf_1320; runbook I),
    later 45k + final. Branch `step-14-sft-scale`.
  - Pods: one CPU-heavy job per pod; two pods at once means one repo clone per pod on the
    volume and watchdogs on the combined rate (plan Sec 1, 4.1).
  - Step 12 (Nov 1): (a)-(e) done and their gate met (7 re-rates with records; head-to-head
    round 1: SFT 500k @30k beat AZ r109 0/34/6 despite rating ~110 lower). Reopened as the
    evals revamp: (f) one panel for every headline model (`random`, `greedy`, `step_20000`,
    `sf_1320` + frozen rungs AZ r109 and SFT 500k @62.5k; 20 games per opponent). Merge into
    `main` after (f).
  - Step 14 (Nov 1): LLM SFT 500k trained (2 passes, 62.5k steps, 19.27 GPU-h, val move loss
    2.40); @10k/20k/30k rated 689/664/689. CNN SFT not built yet (in scope, after Step 17).
  - Step 17 (Nov 1): LLM + MCTS from SFT 500k @30k vs. SFT pass 2 at equal compute (10.0
    GPU-h); branch `step-17-llm-mcts`; runs in parallel with 12(f) on its own pod. Go/no-go:
    16-simulation search adds >= +50 Elo at play time (control running Nov 1).
  - Nov 2: Step 12(f) done (rungs AZ r109 733, SFT 500k @62.5k 775; SFT 500k @30k 735, SFT 50k
    @15k 669, AZ r109 no-search 666, RL run 4 @r20 662). Step 17 done: self-play LLM 687 / 814
    with search vs. SFT @62.5k 775 / 895 (more SFT wins at equal compute; search adds ~+125).
    Both merged into `main` Nov 26.
  - Nov 26 (Derek): goals = power of scaffolding / SFT / RL. Next: Step 14b CNN SFT (500k,
    batch 256, 2 passes, pass 1 and 2 rated on the panel ± search) and new Step 18 CNN RL from
    CNN SFT pass 1 to ~19.3 total GPU-h (AlphaZero settings), one overnight chain with an
    auto-check. Then Step 11. 50k CNN, 2M data, 10 x 128 network dropped.
  - Nov 27: Steps 14b and 18 done, gates met (run on one pod overnight). CNN SFT 500k
    (`cnn_b6c64_n500000_e2_s0`): pass 1 662 / 783 with search, pass 2 742 / 890 (0.003 / 0.008
    GPU-h). CNN RL from pass 1 (`az_b6c64_s0_cnnsft_p1`, r136, 19.33 GPU-h): 698 / 859 (+36 /
    +76 over its start; −44 / −31 vs. pass 2; +126 with search over AlphaZero from scratch).
    AlphaZero self-play measured at ~0–2% GPU, one CPU core at 100% (plan Sec 5 item 13).
    Next: merge `step-14-sft-scale` into `main`; then GPU utilization of the headline rows
    (`eval/gpu_util.py`, plan Step 11 support), then Step 11.
  - Nov 27 (Derek): Step 19 = CNN RL from CNN SFT pass 1 re-run with self-play on 5 worker
    processes (`selfplay_workers`, `search/parallel_selfplay.py`), from-SFT arm only, current
    L4 pod, no other speedups. Benchmark gate (>= 3x positions/hour) -> 19.3 GPU-h -> panel
    evals. Branch `step-19-parallel-selfplay`, notebook 13.
  - Nov 28: Step 19 benchmark gate passed (3.85x at 5 workers; ~585 rounds expected). Second
    pod (Derek): notebook 14 rates Step 18's checkpoint nearest 10.33 GPU-h (= self-play LLM's
    RL compute) +/- search, then notebook 12 with `ARMS=sft500,selfplay_llm` (GPU utilization).
    Logs: self-play LLM trained on 24,937 positions in 4 rounds vs. CNN RL 2,323,726 in 136.
    Derek (Nov 28): the equal-RL-compute point uses Step 19 (5 cores), checkpoint nearest 10.33
    GPU-h (notebook 14 `RUN` default), rated after Step 19's evals (~9 pm); Step 18's is secondary.
  - Nov 28 (night): Step 19 done, gate met: r598 (598 rounds, 10.1M positions) 709 / 868; r315
    (10.29 GPU-h) 716 / 863; Step 18 r75 (10.17) 731 / 886. CNN RL plateaus near pass 2 (742 /
    890); 4x self-play didn't move it. Live GPU log 47.5% (benchmark 47.9%). LLM SFT utilization
    credibly assumed ~97%. Next: merge `step-19-parallel-selfplay` into `main`; Step 11.
  - Nov 28 (Derek): Step 14c = CNN SFT to 6 passes, rate passes 4 and 6 +/- search (notebook 15):
    does SFT climb past the CNN RL plateau (network vs. RL as the limit)? Branch
    `step-14c-cnn-sft-passes`.
  - Nov 29: Step 14c done, gate met: pass 4 802 / 1023, pass 6 846 / 1070 (val loss still falling;
    passes 1-2 reproduce 14b) -- SFT climbs well past the CNN RL plateau, so the plateau is the RL,
    not the network. Step 20 launched 1 pm Nov 29.
  - Nov 29 (night): Step 20 done, gate met: RL from pass 6 fell 846 -> 764 (+2h) -> 731 (+4h) ->
    709 (+8h) without search, 1070 -> 923 with: the recipe pulls any start to ~710 (same as from
    pass 1). Next: merge into `main`; Step 11.
  - Nov 29 (Derek): Step 21 = RL diagnostics before claiming the ~710 fixed level: value-sign unit
    test, Stockfish-validation scores of every CNN checkpoint, teacher-vs-student search check
    (noisy 50-sim target vs. raw policy vs. 50/200/800 sims), self-play vs. panel draws, 9-player
    no-search round-robin. Notebook 17, branch `step-21-rl-diagnostics`. Step 20 (Derek): CNN RL
    from pass 6, 8 GPU-h of RL, 5 workers, Step 19 settings; evals at +2/+4 (no search) and final
    (+/- search). Notebook 16, branch `step-20-cnn-rl-from-p6`.

## How code runs (one source of truth per thing)

1. **Local (Windows, VS Code)** — where code is written. Repo `github.com/derekhe99/Chess_Bot`.
2. **RunPod** (Step 6 onward; Steps 0–5 ran on Colab) — where it executes. On-demand L4
   pod with a network volume at `/workspace`. Repo cloned once to `/workspace/Chess_Bot`,
   `git pull` each session; code is never edited on the pod. Long jobs run headless in
   tmux with a budget-cap watchdog (a background timer that runs
   `runpodctl stop pod $RUNPOD_POD_ID`; `docs/runpod_runbook.md`, plan Sec 1).
   Always attach the network volume to the pod. `HF_TOKEN` is a pod environment variable.
3. **Artifacts** — `artifact_root` in `configs/base.yaml` (`/workspace/chess-ai`):
   `data/processed`, `checkpoints/{sft,llm_rl,alphazero,cnn_sft}`, `results/results.csv`
   (plus `results/games.csv`, one row per eval game, from plan v5 Step 12).
   Artifacts never go to git (`.gitignore` covers `results/`, checkpoints, `*.pt`,
   `*.parquet`, `stockfish/`). `results.csv` is the one file every chart reads; only
   `eval.anchors.ResultsTable` writes it.

- **Branches**: `main` = the last Step whose gate passed. Each Step is built on its own
  branch (`step-N-name`) cut from `main` and merged after its gate passes. Notebooks have
  a `BRANCH` variable in the setup cell.
- LLM checkpoints = LoRA adapter + value head + optimizer state; never the frozen base
  model (re-download it from Hugging Face instead).
- Model loading: `Qwen/Qwen3-0.6B` with `enable_thinking=False`, passed to
  `tokenizer.apply_chat_template` (not to `generate`).

## Commands

- Tests: `python -m pytest tests/ -v` from the repo root. Stockfish tests skip (not fail)
  without the binary.
- Python: keep code 3.10+ compatible.

## Known gotchas

- **Line endings**: Windows checkout uses CRLF; Linux tools may show every file as
  modified. Check real changes with `git diff --ignore-cr-at-eol`.
- **Stockfish is pinned to 19** (`SF_VERSION = "sf_19"` in `engine/stockfish.py`;
  `ensure_stockfish()` asserts the version). Every rating in `results.csv` depends on the
  exact engine; never upgrade it without discussing it first.
- `torchao>=0.16.0` is pinned because Colab's preinstalled version broke peft's LoRA
  dispatch; harmless elsewhere.
