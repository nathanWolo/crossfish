# crossfish

Entry for the UVicAI UTTT tournament (first place) and a CodinGame Ultimate Tic-Tac-Toe engine.

The **active engine is C++**. Its evaluation is a 51,435-parameter
pattern-generator NNUE (`cpp_impl/nnue_b64.hpp`, payload
`cpp_impl/nnue_b64_net.hpp`; net r16_x128_l2400_s1601_rs, whose 27-128-128-32
pattern encoder only runs at start-up) with integer, incremental AVX2 inference.
The bot plays without an opening book since 2026-10-09 (the 4 4 opener is
hard-coded).
`cpp_impl/codingame_nnue.cpp` is the readable CodinGame engine and includes
the eval headers; `cpp_impl/cg_input.cpp` is the bundled/minified C++ file.
**The CodinGame submission file is `cpp_impl/cg_input_native.py`**. Its Python 3
launcher runs the same bot compiled by clang. `cg_input.cpp` is its reference and fallback
([native build](documentation/native_build.md)). Local SPRT compares `cpp_impl/crossfish_dev.hpp` against
the frozen previous in `cpp_impl/crossfish_prev.hpp`.
`cpp_impl/cg_legend_hce.cpp` is a snapshot from the first Legend hit. The
Python tree under `python_impl/` is legacy.

Detailed project documentation:

- [Engine improvement log](documentation/improvement_log.md): the chronological
  record of every accepted and rejected experiment, with its gate
- [NNUE training and runtime implementation](documentation/nnue_training_and_implementation.md):
  the pattern-generator NNUE that is the evaluation, and the MiniNet and macro heads before it
- [Handcrafted evaluation and correction history](documentation/hce_and_correction_history.md)
- [Eval training data and testing tools](documentation/eval_data.md): the self-play/labeling
  pipeline, the win-probability trainer, isolated candidate builds, SPRT shards on a second
  machine and round-robin ratings
- The NNUE experiments' own tools and results: [trainers](tools/experiments/nnue2/README.md) and
  [fast inference, candidate builds, checks and two-net matches](tools/experiments/fast_nnue/README.md)
- [NNUE research reports](documentation/reports/README.md): the full pre-registered write-ups of round 14, the scaling study and round 16
- [CodinGame submission and minifier](documentation/minification.md)
- [Native submission](documentation/native_build.md): the clang build in a Python 3 launcher that is live on CodinGame
- [Gameplay opening book](documentation/play_book.md): the book machinery of the CodinGame bot (no book ships since 2026-10-09)
- [SPRT opening book](documentation/opening_book.md): the frozen starting positions the SPRT harness uses

Hill-climbing Elo is a specific loop: freeze Prev, edit only Dev, prove correctness, then SPRT. Read **Improving the engine** before changing search or eval.

## Verify a change

For the Python oracle, create the optional repo-local environment once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
```

Run this after every engine/rules/eval change. It is fast and deterministic:

```bash
make test
```

That builds and runs the C++ unit tests, the Python rules oracle and the
`tools/test_*.py` suites, validates the SPRT opening book, and compiles the
CodinGame binaries: the readable `codingame_nnue.cpp`, the paste file
`cg_input.cpp` both at `-O3` and with CodinGame's own flags, the HCE-only
`crossfish.cpp`, and the Legend snapshot. CI runs it on every push, alongside
the CodinGame performance gate (see **Compiler and local builds**).

| Target | What it checks |
| --- | --- |
| `make test` | Correctness: perft, make/unmake, Zobrist, legal moves vs an independent oracle, eval internals, search legality / instant wins, plus CG compile |
| `make test-cpp` | C++ unit tests only (`cpp_impl/unit_tests.cpp`) |
| `make test-python` | Independent Python board perft / make-undo / winners (`python_impl/test_rules.py`), plus `tools/test_*.py` |
| `make verify` | The harness's own checks in `test_bots.cpp` (movegen, the 100 ms referee, the opening traversal fingerprint, the pentanomial SPRT maths against a Fishtest reference, eval consistency), then exit (no SPRT) |
| `make -C cpp_impl bench` | Proves a speed-only change is tree-identical: fresh engine per position, identical scores **and** node counts, plus node counts and wall time |
| `make -C cpp_impl port-check` | Proves `codingame_nnue.cpp` searches exactly like Dev (fixed-depth scores and node counts at depths 5, 7, 9), for tree-changing ports too |
| `make sprt` | Strength: Dev vs Prev self-play with SPRT at **90 ms** (slow, noisy) |
| `make book-inspect` | Validate and summarize the 50,000-position SPRT opening book |
| `make opening-book` | Regenerate the depth-16-qualified SPRT opening book (slow; normally do not run) |
| `make roundrobin` | 10k-game pairs at 20 ms/move between the HCE-only `crossfish.cpp` bot, the Legend snapshot and the Python bot (a legacy sanity check, not the shipped engine) |
| `make cg` | Compile the CodinGame bot, the paste file (at `-O3` and with CodinGame's flags) and the HCE bot |
| `make cg-input` | Rebuild `cpp_impl/cg_input.cpp` from `codingame_nnue.cpp` with the minifier |
| `make cg-native` | Rebuild the live submission `cpp_impl/cg_input_native.py` with clang (Linux x86-64 only; `CF_CLANG=/path/to/clang++`; see `documentation/native_build.md`) |
| `make cg-native-check` | The native submission's d5/d7/d9 fingerprint against the readable build, book check and 40 CodinGame-protocol games through the launcher |
| `make -C cpp_impl cg-flags` | Build the paste file with CodinGame's exact command line (`bin/cg_input_cgflags`) |
| `make -C cpp_impl cg-speed` | Same-tree search time of the CodinGame port at `-O3` and with CodinGame's flags; checksums must match |
| `make -C cpp_impl cg-gate` | The CI CodinGame performance gate, locally in a `gcc:11.2` container (needs Docker) |
| `make -C cpp_impl play-book-match` | Gameplay book vs no book from the start position (see `documentation/play_book.md`) |

SPRT answers "is this stronger?". Unit tests answer "did I break the rules, hashing, eval, or search?". Do not skip `make test` because SPRT passed.

Timed referees enforce CodinGame's external clock independently of the bot's
own timer. Any move returned after 100 ms is an immediate loss, and SPRT /
round-robin summaries report timeout counts. Fixed-depth eval tests are exempt
because they intentionally run without a move clock.

SPRT hypotheses can be overridden through the environment. For example, this
tests whether Dev clears +50 Elo instead of the default 0-vs-5 screen:

```bash
SPRT_ELO0=50 SPRT_ELO1=55 make sprt
```

The SPRT opening records are traversed through a deterministic permutation,
not their generation order. `SPRT_GAME_OFFSET=N` starts at opening pair `N` of
that permutation. Use a fresh offset when you want a reading independent of an
earlier run: every SPRT from offset 0 walks the same openings, so
near-identical engines share their early noise. The full list of controls is
under **SPRT contract** below.

## Improving the engine

This section is the process. The goal is Elo on CodinGame Ultimate Tic-Tac-Toe, not a prettier loss, a higher training correlation, or a faster NPS number that plays worse. Other agents will hill-climb from here. Follow the loop; do not invent a parallel scoring system.

CodinGame gives 1000 ms on the first execute per player and 100 ms on later
moves. The fixed center opening, later moves, and official SPRT use a 90 ms
search budget, leaving time for eager evaluator initialization, per-turn setup,
scheduler jitter, search unwinding, and output before the independently
enforced 100 ms deadline. A change is not shipped until it passes that gate
without timeout forfeits. 20 ms is an optional cheap screen, not a ship. The
submission cap is **100,000 characters**.

### The three copies of the engine, and the files around them

| File | Role | Who may edit it |
| --- | --- | --- |
| `cpp_impl/crossfish_prev.hpp` | Frozen baseline. `CrossfishPrev` in SPRT. | Only when **freezing** a landed win. Never during an experiment. |
| `cpp_impl/crossfish_dev.hpp` | The experiment. `CrossfishDev` in SPRT. | The only search/eval file you change while testing. |
| `cpp_impl/nnue_b64.hpp` / `nnue_b64_net.hpp` | The evaluation: the NNUE runtime and its generated payload, shared by Dev, Prev and the CG bot. | Regenerate the payload only for an accepted net, with `tools/nnue_emit_b64_header.py`; the unit tests pin its table hashes. |
| `cpp_impl/mini_eval_d16.hpp` / `macro_eval.hpp` | The D16/H8 MiniNet and macro heads the NNUE replaced. The engines still include them: the macro net is the macro correction history's prior, and the MiniNet header supplies the constraint helper and the CJK14 decoder (the CG bot keeps `macro_eval.hpp` and takes those helpers from `d16_helpers.hpp`). The MiniNet itself no longer evaluates anything. | Leave them. |
| `cpp_impl/mini_eval.hpp` | The retired D8/H4 MiniNet, kept for unit tests of the packed-net code paths. | Do not change. |
| `cpp_impl/global_board.hpp` | Board, movegen, make/unmake, Zobrist. Shared by everyone. | Rules/hash only. Perft is frozen. |
| `cpp_impl/codingame_nnue.cpp` | Readable CG bot; local eval headers are bundled for submission. | After a pass, when porting. Not the experiment. |
| `cpp_impl/cg_input.cpp` | Bundled and minified paste file. | Regenerated from `codingame_nnue.cpp`; never hand-edited. |
| `cpp_impl/play_book.hpp` / `play_book_data.hpp` | Gameplay opening book runtime and its generated payload. | Only through the procedure in `documentation/play_book.md`. |
| `cpp_impl/crossfish.cpp` | Self-contained HCE CG bot; packing source for a new MiniNet emit. | Only if you are emitting a new net or changing the HCE template. |
| `cpp_impl/cg_legend_hce.cpp` | Historical Legend snapshot. | Do not touch. |

`test_bots` plays **Dev vs Prev**. Default (no extra net flags) is the current Dev search/eval against the frozen Prev snapshot. That is the strength gate.

Dev and Prev must stay the same program except for the experiment. If you "clean up" Prev, speed it up, or change its search while testing Dev, the SPRT is no longer measuring the experiment.

### The loop

Do this in order. One hypothesis per loop.

1. **Confirm the freeze.** Prev must be the last *accepted* engine (last SPRT pass that was frozen, or the last shipped CG bot). If Dev already contains leftover failed experiments, revert Dev to Prev before starting. The experiment is the diff `crossfish_dev.hpp` (plus any intended shared-header change) versus `crossfish_prev.hpp`.
2. **Change only Dev** (and shared headers only if the change is truly shared and you understand both sides get it). Do not edit Prev. Do not port to `codingame_nnue.cpp` yet.
3. **One axis.** Eval rewrite *or* search change *or* speed-only rewrite of the same eval *or* a new net. Not two of those in the same SPRT. If you cannot say in one sentence what Prev does that Dev should do better, the experiment is not ready.
4. **`make test`.** Always. SPRT passing a broken engine is how you ship illegal moves or a wrong hash. Unit tests answer "did I break rules, hashing, eval, or search?". SPRT answers "is this stronger?".
5. **Classify the change, then gate** (next subsection). Run **one** SPRT at a time, reserving one physical core for the OS and referee. Do not start a second SPRT on the same machine.
6. **On FAIL or a clearly marginal run:** stop the SPRT, revert Dev to the freeze, write down why it failed (eval, speed, or mixed). Do not keep a failed experiment in Dev as the new baseline.
7. **On PASS:** freeze immediately (copy the accepted Dev into Prev), then port to the CG files, then record the result. Only then start the next experiment.

### Freezing Prev

Freezing is how the hill climb keeps its baseline honest.

- After a real pass, make `crossfish_prev.hpp` a snapshot of the accepted Dev: same search, same eval, same constants. Update the file comment with the date and what was frozen.
- The next experiment starts from that pair being identical except for the new diff.
- Do not leave accepted changes only in Dev. The next agent will treat Prev as the truth and your unfrozen win as noise.
- Do not "improve" Prev to make Dev's SPRT look better. If Prev is weaker than the last ship, a pass is fake.
- Dead parameters in Prev (for example a `can_null` argument that is never read) are not a reason to change Prev behavior. Leave them unless you are freezing a Dev that already removed them.

### SPRT contract

Harness: `cpp_impl/test_bots.cpp`, built as `cpp_impl/bin/test_bots`. Rebuild after every Dev/Prev/header change.

```bash
make -C cpp_impl test          # correctness first
make -C cpp_impl sprt          # official: 90ms, H0=0, H1=+5, one core reserved
make -C cpp_impl book-inspect  # validate the frozen opening artifact
# or, from cpp_impl/bin:
./test_bots                    # 90ms (official bar)
./test_bots 95                 # optional historical comparison
./test_bots 20                 # optional cheap 20ms screen
./test_bots depth 4            # equal depth 4, eval pruning off
```

Default hypotheses: **H0 = 0 Elo**, **H1 = +5 Elo**. The run stops at `|LLR| >= 3` (override with `SPRT_LLR_BOUND`).

- `SPRT PASS: H1 … favored over H0` — accept the change (for that time control).
- `SPRT FAIL: H0 … favored over H1` — reject. This means "not a +5 Elo gain", not "Dev is worse". A true +2 Elo at 90 ms will often fail H0-vs-+5. That is still not a ship.
- `SPRT INCONCLUSIVE` — hit `SPRT_MAX_GAMES` without a decision.

Environment overrides:

| Variable | Meaning |
| --- | --- |
| `SPRT_THINK_MS` | Search allocation (default 90). Ignored for play when `depth` is set. |
| `SPRT_ELO0` / `SPRT_ELO1` | Hypotheses. `ELO1` must be greater than `ELO0`. |
| `SPRT_LLR_BOUND` | Stop when `|LLR|` reaches this (default 3). |
| `SPRT_MAX_GAMES` | Optional cap. 0 = run until LLR decides. |
| `SPRT_THREADS` | Worker count. On Linux the default uses physical-core topology and reserves one core; it falls back to logical CPUs when topology is unavailable. |
| `SPRT_GAME_OFFSET` | Starting index in the deterministic opening permutation. One index produces two color-swapped games. |
| `SPRT_OPENING_BOOK` | Override the shipped book path. `none` or `0` disables the file book and uses the legacy opener selected by `SPRT_BOOK`. |
| `SPRT_BOOK` | Legacy fallback only: 1 selects deterministic seeded 4-8-ply openings and 0 selects unseeded random openings. The shipped file book is the default. |
| `SPRT_PAIR_MODEL` | 1 (default) scores colour-swapped opening pairs with the pentanomial model; 0 is the old per-game trinomial model, for diagnostics only. |
| `SPRT_RESUME_WINS` / `_DRAWS` / `_LOSSES` / `_PENTA` | Resume a stopped run from its last printed line. `SPRT_RESUME_PENTA=LL,LD,MID,DW,WW` is required in the pair model, and `SPRT_GAME_OFFSET` must be the original offset plus half the resumed games (it defaults to half the resumed games, which is right only for a run that started at offset 0). |
| `SPRT_ALLOW_BOOK_WRAP` | Diagnostics only: reuse openings after the book is exhausted. Without it an exhausted book ends the run as inconclusive. |
| `SPRT_CENTER_ENUM` | Diagnostics only: the center-first deterministic opener used for the section 41 opening experiments. |

Example: prove a huge speed win is more than +50 Elo at 90 ms:

```bash
SPRT_ELO0=50 SPRT_ELO1=55 make -C cpp_impl sprt
```

Use a raised H0 only when the first thousands of games already show a blowout. Do not use it to dress up a +8 Elo run.

Each printed line reads like

```text
N: 2748 W: 818 D: 1234 L: 696 Penta=76,287,543,375,93 Elo diff: 15.43 +/- 9.05 LLR: 3.012 timeouts Prev=13 Dev=5 max_ms Prev=158.3 Dev=127.1
```

where `Penta` counts opening pairs from Dev's side (two losses, loss+draw,
split or two draws, win+draw, two wins), `timeouts` counts external-referee
forfeits and `max_ms` is each engine's slowest reply. The header also prints
**Prev NPS** and **Dev NPS** from a 1-second startpos search. Treat NPS as a
speed signal, not a strength score: it varies by several percent between
hosts and between runs.

Normal SPRTs load `cpp_impl/opening_book.bin`. Its 50,000 positions were
selected by a frozen merged baseline, independently searched to depth 16, and
limited to an absolute baseline score of 300. Each position is played twice
with colors swapped and scored as one pentanomial pair, so the book covers
100,000 games before an opening would repeat; the harness never reuses one
silently. Missing the expected book is an error rather than a silent
fallback. See the [opening-book guide](documentation/opening_book.md) before
regenerating or replacing it.

When the original 10,000-position book replaced random openings, a controlled
2,000-game comparison measured the same candidate at **+24.01 +/- 11.59 Elo**
with 42.2% draws on the book, versus **+6.95 +/- 12.67 Elo** and 30.8% draws
on the legacy random opener. Balanced, reasonable openings leave more room for
the engine change to decide the game; full methodology and caveats are in the
guide.

Referee forfeits count in W/D/L exactly as they would on CodinGame. A candidate that gains nodes by overrunning the clock is weaker, not
faster.

`depth N` sets a fixed search depth and turns **eval pruning off on both sides** (`g_disable_eval_prune`: no RFP / futility / qsearch-delta). That is the equal-depth gate: same node budget in ply, so a loss means a worse leaf, not a slower one.

### Which gate, in which order

| Kind of change | First gate | Then | Ship only after |
| --- | --- | --- | --- |
| Different leaf / different net / different HCE weights | `depth 4` | optional 20 ms, then **90 ms** | Official 90 ms pass. Depth-only is not enough. |
| Same eval, faster implementation (LUTs, MiniNet projection, AVX) | `make -C cpp_impl bench` must print **IDENTICAL** | optional 20 ms, then **90 ms** | Official 90 ms pass. If `bench` reports any node-count difference, the "speedup" changed the eval and the SPRT would be measuring something else. |
| Search (LMR, TT, move order, pruning) | optional 20 ms | **90 ms** | Official 90 ms pass. Equal-depth can lie: more nodes at a fixed depth is not the CG game. |
| Bug fix (the old behaviour is wrong, not just weaker) | `make test` plus a test or trace that shows the bug | **90 ms** with `SPRT_ELO0=-5 SPRT_ELO1=0` | Non-regression pass. Say in the PR that it is a bug fix; a strength claim still needs H0=0, H1=+5. |
| CodinGame port only (no Dev change) | `make -C cpp_impl port-check` (tree-changing) or `cg_selfcheck` before/after (tree-identical) | the CodinGame performance gate in CI | Gate passes; for a speed claim, a new-vs-old match with both paste files built with CodinGame's flags. |
| Gameplay opening book (`play_book_data.hpp`) | `make -C cpp_impl play-book` (pack + check against the text book, every stored move) | `play-book-match` from the start position, plus a paired run against a different engine, same seed for old and new book; a second-player book on the ladder (two submissions, second player against the top bots whose agents did not change) | The official SPRT starts from its own 50,000 openings and never reaches the book, and self-play against our own engine does not resolve a second-player book; see `documentation/play_book.md`. |

Do not skip `make test` because a gate passed.

**`test_bots depth N` is not an equivalence test.** Each worker reuses one
engine pair across the two games of an opening pair, so it carries
transposition, history and correction-history state into the second game. A Dev
that was *provably* tree-identical to Prev measured **-8.44 +/- 23.84 Elo**
there at N=700. Use `make -C cpp_impl bench`, which builds a fresh engine per
position and requires identical scores **and** identical node counts; that is
the only real proof that a speed-only rewrite left the eval alone. Its `walk`
mode replays a scripted game through one engine at a real move budget and
reports mean completed root depth, which is the quantity a speed win has to
convert into: calibration on the round-nine host is **+3.3% nodes = +0.167
ply**.

A tree-changing candidate cannot be screened by node count at all. Round nine
measured a 16x transposition table searching 3.9% *more* nodes than the
shipped one, because the pseudo-singular extension fires on any sufficiently
deep TT hit, so a higher hit rate buys extra extensions. Fewer nodes is not
better and more nodes is not worse; only depth-at-equal-time and Elo are.

Kill a run that is clearly not going to a +5 pass: Elo stuck around 0 to +3 after many thousands of games, LLR wandering near 0. Waiting for H0 at 20k games is a waste of the machine. Record the last line and revert.

### Correctness checklist

Run `make test` after any rules, hash, eval, or search edit. It builds C++ unit tests, the Python rules oracle, and the CG binaries.

If you change HCE, `eval_consistency` in `unit_tests.cpp` still has to match `eval_diffs` / `eval_parts`. A LUT rewrite that disagrees with the linear features is a bug even if it is faster.

If you change the NNUE runtime (`nnue_b64.hpp`) or its payload, the `nnue_*` unit tests must pass: the baked tables' hashes and scales (update them only with a new net, from `python tools/nnue_emit_b64_header.py --check`), fixed-position evals through three paths, and incremental == from scratch == a scalar reference over a search-like walk, including the empty board (tt_hash 0; an unset stack entry is `kNoKey`). The bake must stay bit-exact: fixed float operation order and **no FMA**. A new search entry point must call `fnnue_stack.refresh_root(board)` (a missing one is still correct, just slower: a broken chain refreshes from scratch).

If you change the MiniNet or its packing, the scalar reference `d16_evaluate_mini` and the fast factored path `d16_evaluate_mini_fast` must agree within 8 eval units on random games, and the macro lookup must equal `evaluate_macro_key` exactly (`d16_fast_matches_scalar` in `unit_tests.cpp`). The AVX paths are **mul+add, not FMA**, so they match the scalar net.

Large tables (`1<<18` scores, threat maps, MiniNet projections, the NNUE's 25.6 MB of baked rows) must be `static inline` (BSS), not instance members. Instance arrays of that size overflow the 1 MB Windows stack and kill `match` workers. CodinGame's Linux stack may hide this. `codingame_nnue.cpp` already hit it.

Do not put a 1 MB table on `main`'s stack in the CG file.

Startpos perft is frozen in C++ and Python. If one suite's counts change, update the other in the same commit. Do not "fix" perft to match a movegen bug.

| Depth | Nodes |
| ---: | ---: |
| 1 | 81 |
| 2 | 720 |
| 3 | 6336 |
| 4 | 55080 |
| 5 | 473256 |

### What is not strength

These have already fooled people in this repo:

- **Holdout MAE / correlation.** A net can fit search scores better and still play the same moves (equal-depth ~0 Elo).
- **Beating static HCE on a dump.** MiniNet only runs at qsearch leaves when HCE is inside the window. Training on mates and fail-highs that search never asks the net about is the wrong target.
- **Scaling MiniNet width (D) on old HCE-only depth-6 labels.** Extra unused concat; mixer stays tiny. Measured ~0 Elo at equal depth vs the D=8 H=4 residual shipped at the time. (The later D16/H8 net won because it was trained on better labels and packed to stay cheap.)
- **A full Stockfish-style NNUE with a better holdout fit.** The per-cell one of section 53 replaced HCE, MiniNet and macro and lost 193-296 Elo at equal depth. What won (section 56) was a pattern-level first layer, 176M self-labelled positions, the 8 board symmetries, a much longer schedule, and integer incremental inference: the same kind of net as a float hook lost 255 Elo at 20 ms at 0.8% of the speed.
- **More data, or more epochs, for the NNUE.** At equal steps all 176M depth-8 rows lost 40 Elo to 57 epochs on 9.34M rows; 114 and 200 epochs lost 10 and 21; a 128-lane net fitted better and lost 6 to its speed (improvement log section 56).
- **A much wider mixer (H=128) at 20 ms.** NPS collapse, hundreds of Elo lost.
- **A slower better leaf.** A +10 Elo equal-depth eval with a 5% NPS tax can be ~0 at 20 ms.
- **SPRT against a Prev you just weakened or against old HCE when the ship is MiniNet.** Gate vs the frozen ship, not vs a convenient opponent.
- **Nodes per move in a CodinGame log, compared across games.** `N` depends on the position and on how much of the clock the search used; compare the same position, or use `make -C cpp_impl cg-speed` and the CI gate.
- **A local speed-up alone.** The SPRT builds at `-O3`; CodinGame builds without `-O`. A change that is fast locally can be slow on CodinGame, and the reverse (improvement log section 47 was worth +163 there and nothing locally).

Early-game positions are where HCE is weakest (minis not yet decided). If you train a net, bias data toward low ply, not only late self-play. Label with a `datagen` built from an unpatched Dev, or the candidate becomes its own teacher.

### Shipping to CodinGame

A Dev SPRT pass does **not** update the CG bot. `codingame_nnue.cpp` keeps a
standalone copy of the search but shares generated packed-eval headers. After
a freeze:

1. Port accepted search changes into `codingame_nnue.cpp`, following the
   CodinGame compiler rules below (`always_inline` helpers, no `std::`
   containers on the hot path). For a new net, regenerate
   `nnue_b64_net.hpp` with `tools/nnue_emit_b64_header.py` (it derives the
   integer scales itself) and update the values the tests pin: the table
   hashes, scales and 16 fixed-position evals in `unit_tests.cpp`, and the
   payload hash, length, scales and table hashes in
   `tools/test_nnue_emit_b64_header.py` (see section 10 of
   `documentation/nnue_training_and_implementation.md`);
   Dev, Prev and the bot all read that one header. Keep large LUTs in static
   storage. With no book (the default since 2026-10-09: an empty
   `cpp_impl/play_book.txt`, `PLAY_BOOK_ENTRIES 0`) a new net needs no book
   step. **If a book is restored, a new net needs it re-packed**: its payload
   is coded with the net's move ordering, so run `make -C cpp_impl play-book`
   (from `cpp_impl/play_book.txt`) and commit `play_book_data.hpp`. A stale
   book is refused at start-up (`cg_selfcheck` prints `book=FAILED` and exits
   1; `test_play_book` fails), and the bot would play without a book.
2. Prove the port: `make -C cpp_impl port-check` must print IDENTICAL at every
   depth (the CG search against Dev). For a tree-identical change,
   `cg_selfcheck` checksums must also match their pre-port values.
3. Run `make -C cpp_impl cg-input`; the minifier recursively inlines local
   headers before shortening the source. The CI gate fails if the committed
   `cg_input.cpp` is not exactly this output.
4. Confirm the minifier's count is under 100,000 and that the CodinGame
   performance gate passes. If you paste the C++ file, paste **that** file,
   not the readable source. Its first line must be `#pragma GCC optimize("O3")`; a
   paste without it searches about a fifth of its normal nodes per move,
   which the bot's `N` output shows at once.
5. Rebuild the live submission on Linux: `CF_CLANG=/path/to/clang++ make
   cg-native`, then `make cg-native-check` (IDENTICAL at depths 5, 7 and 9,
   40/40 protocol games). On a host newer than Ubuntu 22.04 (glibc above 2.36)
   use the user-space route of `documentation/native_build.md` section 3. Commit `cpp_impl/cg_input_native.py` and
   `tools/cg_native/manifest.json`; `tools/test_cg_native.py` fails in CI if
   the bot's sources changed after the last native build. Paste
   `cg_input_native.py` into CodinGame with the language set to **Python 3**
   (`documentation/native_build.md`). Never in a contest: there, submit
   `cg_input.cpp` as C++.
6. Record the result: the SPRT line (N, W/D/L, pentanomial counts, Elo, LLR,
   hypotheses, timeouts, NPS) in a new improvement-log section, and a row in
   **Latest strength result**.

`nnue_emit_mininet_cg.py` (the legacy MiniNet packer) minifies by default and has a coarse vs-HCE match (`Elo < -80` fails). That is a packing-smoke test, not the Dev-vs-Prev gate.

### Compiler and local builds

```text
-O3 -std=c++17 -mavx2 -mbmi -mbmi2 -mlzcnt -mpopcnt -pthread
```

**CodinGame does not compile with those flags.** Its C++ command line is g++
11.2 with `-std=gnu++17 -Werror=return-type -g -pthread` and **no `-O`**.
At a global `-O0`, `#pragma GCC optimize("O3")` still optimizes each
function, but GCC inlines only `always_inline` functions, so every
`std::array::operator[]`, `std::min` and small helper becomes a real call.
Until round ten the shipped bot therefore searched about 150k nodes per move
on CodinGame against 700k in every local test (a 4.5x gap no SPRT could see).
The CG source now puts the optimize pragmas before the includes, marks its
helpers `always_inline`, and uses `cf_array` / `cf_min` / `cf_max` instead
of the std versions. Keep it that way:

- `make -C cpp_impl cg-flags` (part of `make test`) builds `cg_input.cpp`
  with CodinGame's exact command line (`g++-11` if installed).
- `make -C cpp_impl cg-speed` times the CodinGame port on an identical tree
  at `-O3` and with CodinGame's flags (`cg_selfcheck 30 13`); the checksum
  lines must match and the seconds should be within a few percent. A new
  helper that is not `always_inline` shows up here and nowhere else.
  `python tools/cg_speed_check.py <bot> [<bot> ...]` compares nodes per move
  through the real protocol, but its games diverge with timing, so it only
  resolves large gaps (identical trees have read 630k vs 716k).
- Never add `std::` containers or algorithms to the CG hot path. Large
  tables that must live on the heap use `cf_heap_array` (the transposition
  table was a `std::vector` until round ten's follow-up).
- Mark every new hot-path helper `always_inline`, including templated ones
  and ones whose signature wraps across lines. That includes helpers in the
  eval headers: `nnue_b64.hpp`'s per-move and per-evaluation helpers carry
  it, and `tools/nnue_emit_macro_header.py` emits `evaluate_macro_key` with
  it, so regenerate rather than hand-edit.
- To see what is still out of line, build the readable source the CodinGame
  way and list the `call` targets inside `CrossfishDev::search`,
  `CrossfishDev::qsearch` and `CrossfishDev::search_leaf`:
  `g++-11 -std=gnu++17 -Werror=return-type -g -pthread -Icpp_impl -o /tmp/cg cpp_impl/codingame_nnue.cpp && objdump -d -C --no-show-raw-insn /tmp/cg`.
  Only recursion, the `std::chrono` clock read (once per 128 nodes),
  `memcpy`/`memmove`, `__stack_chk_fail`, the never-taken lazy
  `macro_load_packed()` branch and the NNUE's `b64::eval_avx` and
  `b64::Stack::sync` (one call per uncached evaluation, as in the build
  verified before the port) should remain.

**CodinGame performance gate.** Every pull request (and every push to a
branch other than `main`) runs `tools/cg_perf_gate.py` in a `gcc:11.2` Linux container
(`tools/cg_gate/Dockerfile`, workflow `cg-perf-gate`), which builds the paste
file exactly as CodinGame does and compares it with `main`:

| Check | Fails when |
| --- | --- |
| fresh | `cg_input.cpp` is not the minifier's current output of `codingame_nnue.cpp` |
| size | over 100,000 characters (UTF-16 units) |
| speed | nodes per millisecond over full-budget replies (80 ms or more), paired protocol games vs a random opponent: slower than base by more than 5% *and* the 95% interval below 1 |
| eval change | not a check of its own: `tools/cg_gate/eval_change.json` declares an intentional eval-architecture change against one base paste file (by sha256). Against that base, **speed** passes only inside the declared nodes/ms range and fails outside it at either end; against any other base the file is ignored and the summary says so. A malformed file fails the gate |
| inlining | the CodinGame-flags build below 85% of the same source at `-O3` (a hot helper lost `always_inline`) |
| latency | first reply 1,000 ms or more, or the 99th percentile of later replies 95 ms or more |
| smoke | candidate vs base at 90 ms (200 games, random openings): timeouts over 1%, or a score significantly below base (Elo is informational; strength is the SPRT's job) |
| book | `tools/play_book_protocol_check.py` fails on the candidate build |

A net that is slower per node but stronger would fail **speed** on the change
itself, so its pull request checks in `eval_change.json` with the reason and
evidence, the base's `cg_input.cpp` sha256 and the expected ratio range
(the NNUE declared [0.45, 0.70] and measured 0.553 on the laptop). Delete the
file once the change has merged; `--ignore-eval-change` and
`--eval-change FILE` override it.

Locally: `make -C cpp_impl cg-gate` (needs Docker; `CG_GATE_BASE=<rev>` to
compare with another revision), or `python tools/cg_perf_gate.py` on Linux with
g++ installed. A non-GCC compiler is refused: clang ignores the source's
`#pragma GCC optimize/target`, so its build says nothing about CodinGame
(`--allow-non-gcc` runs a labelled dry run; its inlining check fails, as it
should).

CI (`.github/workflows/`) runs `make test` on Ubuntu (`tests`, on every push
and pull request) and the performance gate above (`cg-perf-gate`, on pull
requests and pushes to branches other than `main`). A local
Windows toolchain that matches the `-O3` flags is enough for SPRT. Do not
enable FMA in MiniNet; it will disagree with the scalar reference.

`make -C cpp_impl sprt` rebuilds `bin/test_bots` when headers change, then runs it. If you run a stale `test_bots` binary, you are SPRTing yesterday's Dev.

### Rules for an auto-research agent

- One hypothesis, one Dev diff, one SPRT sequence. Log the hypothesis in the commit or the SPRT header comment.
- Revert Dev to Prev after every failed or killed gate. Do not stack unproven diffs.
- Freeze Prev on every pass before the next idea. Hill-climbing without a freeze is measuring against a moving leftover.
- Prefer the next experiment that is *cheap to falsify*: a LUT that must match `eval_consistency`, a search constant, a qsearch skip. Do not start with a new architecture and a week of training.
- If depth 4 is ~0 and 90 ms is a big win, you shipped speed. If depth 4 wins and 90 ms dies, you shipped a slow eval; make it cheaper or drop it.
- If 90 ms Elo is +1 to +3 after ~8k games, kill it. It will not clear H1 = +5 in a useful amount of time. A 20 ms screen that is already stuck near 0 can save the machine.
- Never run two SPRTs at once. Never edit Prev "just for the test". Never ship `codingame_nnue.cpp` from an unfrozen Dev.
- Sequential gates: depth 4 (if eval) → optional 20 ms screen → official 90 ms. Stop at the first fail. Do not ship on 20 ms alone.
- Sequential passes do not add. Rounds ten and eleven passed at +9.2 and +11.0 against moving baselines and measured +15.4 as one bundle. When several accepted steps ship together, measure the bundle against `main` directly.
- A reviewer should be able to reproduce the claim: say which offset (`SPRT_GAME_OFFSET`) and seed a run used. An SPRT stops at its first LLR crossing, so the Elo it prints is biased upward; an independent rerun on fresh openings usually lands lower. The reviews recorded in improvement-log sections 47, 48 and 51 all did; round ten alone went from +9.2 to +3.1.
- The local SPRT cannot see anything CodinGame's compiler does. Every port must pass `port-check` and the CodinGame performance gate as well as the SPRT.

## CodinGame file and minifier

CodinGame's source cap is **100,000 characters**, counted as UTF-16 code
units. The NNUE generator (42,682 characters) and the macro net (1,641) are
packed at 15 bits per character on the U15 alphabet (so was the opening book,
1,895 characters, until it was dropped on 2026-10-09)
(CJK ideographs plus a private-use range, see
`documentation/minification.md`), so the file is larger in bytes than in
counted characters; trust the minifier's count, not `wc -c`.
`cpp_impl/cg_input.cpp` is the C++ submission; the readable source and generated
headers are intentionally kept separate for review. The file is **82,342
characters** (17,658 left).

**The native submission is `cpp_impl/cg_input_native.py`** (Python 3,
77,069 characters). It contains the same bot as `cg_input.cpp`, built by clang 23 with
`-O3 -march=haswell`, xz-compressed and U15-encoded into a launcher that execs
it. In the original October test the native build searched the same tree
about 7.5% faster than CodinGame's g++ build (GSPRT [0, 5] H1 at 5,400 games
at 62 ms, about +6 to +8 Elo). `make cg-native` rebuilds it on Linux and
`make cg-native-check` verifies it. See [native_build.md](documentation/native_build.md), which also
covers the rules (fine on the bot-programming ladder, not in contests) and
how to switch back to the C++ paste.

`tools/cg_minify.py` is an ice4-style minifier: it can inline local quoted
headers, strips comments and indentation, renames identifiers, turns the most
repeated token runs (`int`, `return`, `__attribute__((always_inline))`, ...)
into one- or two-letter `#define`s, and packs tokens. It does not change
search or eval: `make -C cpp_impl cg-min-check` minifies the self-check
harness itself and requires the same fixed-depth checksums as the readable
build. Rebuild the paste file after editing the readable source:

```bash
python3 tools/cg_minify.py cpp_impl/codingame_nnue.cpp \
  -o cpp_impl/cg_input.cpp --inline-local
```

See the [minification guide](documentation/minification.md) for the complete
source-to-submission pipeline, neural payload encoding, minifier
implementation, and validation procedure.

`--no-rename` is whitespace-only (no identifier shortening). A new net goes in through `tools/nnue_emit_b64_header.py` (it writes `cpp_impl/nnue_b64_net.hpp`), followed by `make -C cpp_impl cg-input`.

## Opening book

**No book ships since 2026-10-09** (the owner's ruling, improvement log
section 69). The bot opens 4 4 when it moves first (hard-coded) and searches
every other move. `cpp_impl/play_book.txt` is empty and
`cpp_impl/play_book_data.hpp` is the no-book payload that `make -C cpp_impl
play-book` packs from it (`PLAY_BOOK_ENTRIES 0`, fingerprint 0, no payload):
`pb_init` decodes nothing and `pb_lookup` never returns a move.
`cg_selfcheck` prints `book=none entries=0` and exits 0, and every check
(`play-book-check`, `play-book-protocol`, `cg-native-check`, the CI gate's
exact book check) accepts that state. A net swap needs no book step.

Why: on the ladder (2026-10-08, section 68) the deep-search second-player
book s5 scored 0.207 ± 0.040 as second player against the seven top bots and
no second-player book 0.231 ± 0.043, level; a later snapshot scored -0.06
against a same-night no-book control (2026-10-09); and every book has to be
re-packed and re-tested for each net. The last shipped book was uttt.ai's
first-player half (8,828 positions) plus s5 (1,646 positions), 10,474
positions in 1,895 characters, stored without keys as the arithmetic-coded
decisions of a fixed walk with the NNUE's move ordering as the model (payload
format 2, up to three moves per position). In September, with the pre-NNUE
engine, the uttt.ai book was worth **+99.4 ± 11.2** head-to-head against the
plain engine; with the NNUE engine the self-play value was gone (+8.6 ±
12.1).

The machinery stays. To bring a book back, put a text book in
`cpp_impl/play_book.txt` (the s5 book: `git show
4919ed7:cpp_impl/play_book.txt`) and run `make -C cpp_impl play-book`, which
re-packs it under the current net. Design, measurements and the procedure
are in `documentation/play_book.md`.

## Latest strength result

On 2026-12-21, the new search passed the official 90 ms SPRT against
the October W1 freeze (`219f0f8`) after 7,536 games. The result was
**+5.26 ± 4.18 Elo**, LLR +3.023 (0 vs +5), with no timeouts.
Quiet moves ranked third or later now get one ply less reduction when
their ordering score reaches 100. This keeps more depth for promising
alternatives. At 53 ms, fixed samples on fresh openings gave **+7.76 ±
4.81 Elo** for Dev in 6,000 games and **+9.38 ± 5.74 Elo** for the native
launcher in 4,000 games. See [improvement log §70](documentation/improvement_log.md#70-search-high-scoring-late-moves-one-ply-deeper-21-december-2026)
for the experiment and how to reproduce the match before the freeze.

On 2026-10-09 the net **r16_x128_l2400_s1601_rs** ("W1") replaced
r14_d5_final_s2_rs as the evaluation, and the bot dropped its opening book
(improvement log section 69). W1 starts from r14's unscaled checkpoint
(`r14_d5_final_s2`; r14_d5_final_s2_rs is its rescaled copy) with its pattern
encoder widened from 27-64-64-32 to 27-128-128-32 (function-preserving: the
new units' outgoing weights start at zero), then trained 2.4G more rows with
the recipe of the matched control C3 and its eval rescaled by 1/1.0787;
51,435 parameters. The tests against r14 measure the widening and the 2.4G
rows together; the test against C3 isolates the widening. The encoder only
runs in the start-up bake, so the per-node search code and speed are r14's.
Pre-registered tests, desktop and Dell pooled, bookless engines:

| Test | Games | Elo (95%) | Verdict |
| --- | ---: | --- | --- |
| vs r14, 20 ms, GSPRT [0, +5] | 2,310 | **+15.20 ± 9.08** | H1 (LLR +2.95) |
| vs r14 at CodinGame compute, fixed length | 4,000 | **+13.82 ± 5.94** | [+7.88, +19.76] |
| vs C3 (the same 2.4G rows without the widening), 20 ms, GSPRT [0, +5] | 10,930 | **+5.12 ± 4.12** | H1 (LLR +2.96) |

On the CodinGame ladder the gain is **below resolution**: two W1 agents
against a same-evening r14 control scored -0.042 as second player (95%
[-0.090, +0.023], clustered by opening) and -0.004 as first player, and a
two-agents-per-arm test detects a +14 Elo change with only about 10-15%
probability; it neither confirms nor refutes the self-play gain. With all
four W1 agents (2026-10-10, submitted in the order W1 W1 control control W1
W1, so the pair after the control brackets it in time) the second player's
difference is -0.046 (clustered 95% [-0.090, +0.010]) and the first
player's -0.024 (95% [-0.047, +0.003]): still no significant difference, so
the ladder remains below resolution, but the P2 interval's upper end is now
just under the self-play-sized +0.013, so whether the gain transfers to the
second player's games is uncertain and opponent-specific (worse against
morph, RoboStac, karliso and Babebibobu, better against MrSubZero, AllanB,
Fancheng, Daporan and Apostolique; FINDINGS A19). W1 (#6 30.55, #6 30.61;
resubmitted 2026-10-10, #8 30.21 and #9 29.97) is the live build. The first turn, which now bakes the wider
encoder, takes about 415 ms on the Dell of its 1,000 ms (no timeout on our
side in the four agents' 1,040 ladder games).
The October W1 paste file was **82,191 characters** (17,809 left) and the
native launcher **77,297**. The live launcher at the time
(`dd33df97…`, 82,112 characters) was built before the
no-book mode existed, from runtime B's format-1 book code and a hand-written
empty book that its fingerprint check refused; it plays identically (the
selfchecks match at eight settings; only the book line differs, book=FAILED
there).

On 2026-10-08 the **second player's opening book** became crossfish's own
deep-search book (improvement log section 68): snapshot s5 of the P2 book
builder, 1,646 positions whose moves come from depth-32 searches (at 228,
where two such searches and the depth-28 every-move scan gave three different
moves, the scan's best), capped at ply 24, with two or three near-tied moves
at five positions that the bot picks between at random (payload format 2).
The engine and the first
player's book are unchanged. Self-play cannot judge a second-player book
(against our own engine, book and no-book builds come out even), so the test
was the ladder: the live engine (main adda324, native) with three
second-player books, two submissions each, as second player against the
seven top bots whose agents did not change:

| Second player's book | W-L-D vs the top 7 | Score | Placements |
| --- | ---: | ---: | --- |
| uttt.ai's (the control, 2026-10-06) | 4-114-8 | 0.063 ± 0.019 (n 126) | #6 32.27, #5 33.30 |
| none (only the root reply) | 13-55-10 | 0.231 ± 0.043 (n 78) | #4 32.22, #4 32.73 |
| **deep search (s5)** | **9-53-13** | **0.207 ± 0.040 (n 75)** | **#4 32.32, #3 32.69** |

Against the control, s5 is **+0.143 ± 0.044** and no book +0.167 ± 0.047
(1 s.e.): both clear the pre-registered bar of the control plus two standard
errors, so the old second-player half was costing points. s5 and no book
are level (-0.024 ± 0.059), and by the pre-registered rule the deep-search
book stayed. Our side timed out once in 558 games (first player, move 21, out
of book). The field changed between the control's day and the test's (new
agents of AllanB, Apostolique, Babebibobu, RoboStac and sZoom), so the
placements are not comparable across the two days. At the time, `main`'s
native submission was the live file byte for byte (sha256 `775c3208…`,
68,860 characters) and its paste file was **69,861 characters** (30,139
left).

On 2026-10-07 **ProbCut** joined the search (improvement log section 67): at a
null-window node of depth 5 or more, the first three ordered moves get a
qsearch and then a (depth - 4) search against beta + 60 pawns, and a move that
holds that raised bound cuts the node. A full-depth re-search finds 0.5% of
those cuts wrong. Against the r14 freeze at 90 ms (openings from 31000):

```text
90 ms: N 1584 W 328 D 1001 L 255
Penta: 13 / 138 / 421 / 203 / 17
Elo diff: +16.0 +/- 9.2
LLR: +3.03 (H0=0, H1=+5) - PASS
Timeouts: Prev=7 Dev=2
```

Along 214 replayed games at 90 ms it completes +0.42 ply more on average,
+0.8 to +1.1 ply in the middlegame (40-59 open squares), at the same node
rate. A 30-pawn margin passed too (+16.5 +/- 9.4) and tied 60 head to head
(0.0 +/- 13.0, N=744); 60 cuts a third as often wrongly. Multi-ProbCut on top
(an extra depth - 6 check, a fail-low cut) failed, -9.7 +/- 8.7. A second SPRT at
CodinGame compute (desktop and ThinkPad, other openings) passed too: N 2534,
563-1527-444, +16.3 +/- 8.0, LLR +4.15.

On 2026-10-04 the net **r14_d5_final_s2_rs** replaced r13w_20 as the
evaluation (improvement log section 65): r13w_20's own weights fine-tuned
for 600M rows on round thirteen's data and labels with the two trainer
changes a pre-registered factorial kept, a WDL contradiction filter on the
self-play rows and a power loss (power 2.5, asymmetry 0.2), its eval then
rescaled by 1/1.047 to r13w_20's spread. Same architecture, runtime, speed
and scales; the payload and the re-packed opening book change. The shipped
engine's booked paste builds against r13w_20's, 4,000 fresh-opening games
at 90 ms (the paste's match mode with CodinGame's rules,
`datasets/nnue2/r14/eval/gauntlet.py`):

```text
90 ms: N 4000 W 777 D 2551 L 672
Penta: 29 / 417 / 1028 / 472 / 54
Elo diff: +9.1 +/- 5.9
Forfeits: 0
```

The pre-registered 90 ms GSPRT [0, 6] accepted at 4,200 games (LLR +3.32),
and at the Dell's CodinGame compute (62 ms x 3 threads) it is +12.9 +/- 6.4
over 4,000 games. On the CodinGame ladder the gain is below resolution: two
submissions placed #4 (33.19) and #3 (33.30), and moving second against the
top seven it scores 0.074 +/- 0.018 against r13w_20's 0.064 with the same
book, so no measurable change and no regression. The paste file is
**72,914 characters** (27,086 left).

On 2026-10-01 the net **r13w_20** replaced r12_M2 as the evaluation
(improvement log section 64): r12_M2's own weights fine-tuned for 2.4G rows
on round thirteen's data (80M rows of depth-13 self-play by the current
engine, eval2 and the SPRT dumps relabelled by it, a new holdout of 193k
ladder positions), the longest fine-tune of an Optuna search over the
training recipe. Same architecture, runtime and speed; the payload, its
scales and the re-packed opening book change. The shipped engine's paste
file with it against main's, 1,000 games at 90 ms through CodinGame's
protocol (`cg_match.py`, 5 referees):

```text
90 ms: N 1000 W 321 D 404 L 275
Penta: 4 / 80 / 296 / 106 / 14
Elo diff: +16.0 +/- 10.9
Forfeits: 0
```

In the candidate harness it is +16.6 +/- 5.3 over r12_M2 at 20 ms (13,000
games) and +20.2 +/- 12.4 at the Dell's CodinGame compute (62 ms x 3
threads, 1,000 games); offline, +22.9 Elo estimated on the four holdouts.
r13w_11, the 1.2G-row fine-tune that was ship-tested first, measured +11.8
+/- 11.0, +11.0 and +9.4 the same three ways. The paste file is **72,803
characters** (27,197 left). A CodinGame-scaled SPRT is not possible net
against net (Dev and Prev share the net header); the IDE paste test and CI's
performance gate are still to run.

On 2026-09-30 futility pruning got per-node margins: unless the side to move
holds a live global two-in-a-row, the margin tightens to 15 / 20 / 50 pawns
while 60+ / 45-59 / 30-44 empty squares remain on undecided miniboards (never
above the old move-number rule). Official 90 ms SPRT against the
round-thirteen freeze:

```text
90 ms: N 3062 W 610 D 1930 L 522
Penta: 21 / 317 / 790 / 359 / 44
Elo diff: +9.99 +/- 6.79
LLR: +3.13 (H0=0, H1=+5) — PASS
Timeouts: Prev=17 Dev=15
```

See section 59 of the improvement log. The paste file was 95,874
characters (4,126 left).

On 2026-09-30 the paste file went from 95,927 to 72,105 characters with
the same program (improvement log section 63): a `#define` pass in the
minifier (-15,044), the opening book arithmetic-coded with the NNUE's move
ordering as its model (13,456 -> 5,794 payload characters), and 15 payload
bits per character instead of 14 (the U15 alphabet). `cg-min-check`,
`port-check` and the CodinGame-flags node rate are unchanged; the first turn
takes about 300 ms of its 1,000 ms with CodinGame's flags (was 250) because
the book decode now evaluates the book's children. With sections 61 and 62
merged and the book's net fingerprint it is **73,088 characters**.

On 2026-09-29 speed round thirteen passed the official 90 ms SPRT against the
r12_M2 freeze: three tree-identical speedups (make/unmake stop maintaining the
dead HCE and MiniNet state, a faster NNUE forward pass, an 8-byte 2^15 eval
cache; +4.5% on `speed_ab`) plus tighter reverse-futility and futility margins
before move 28, where instrumented searches show the NNUE's static eval almost
never misjudges a node by a margin's worth:

```text
90 ms: N 3684 W 768 D 2243 L 673
Penta: 41 / 377 / 907 / 480 / 37
Elo diff: +8.96 +/- 6.31
LLR: +3.09 (H0=0, H1=+5) — PASS
Timeouts: Prev=35 Dev=33
```

See section 58 of the improvement log.

The October W1 submission used the round-eleven search with the mate-window
pruning fix and ProbCut, the pattern-generator NNUE as its whole evaluation
(net r16_x128_l2400_s1601_rs since 2026-10-09, r14_d5_final_s2_rs from
2026-10-04, r13w_20 before it), the CodinGame-compiler inlining work, and no
opening book since 2026-10-09 (the uttt.ai book before it; from 2026-10-08
only its first-player half, the second player's book being the deep-search
one). On 2026-10-04 it was **72,914 characters**, 27,086
under the cap (the minifier's count; `wc -c` reports UTF-8 bytes); this exact
file was submitted twice on 2026-10-04 and placed #4 (33.19) and #3 (33.30). The 2026-09-27 submission (94,922 characters,
net B64_d5M_57ep) finished placement at **rank 1** of CodinGame's Ultimate
Tic-Tac-Toe ladder. Replies take 90.1-90.5 ms against the 100 ms referee. With
r14 (64-wide encoder, NNUE bake about 50 ms), built with CodinGame's flags on
the laptop, the first turn took about 175-220 ms of its 1,000 ms alone, and
up to about 380-470 ms when two bots started together on one pinned laptop
E-core in referee games. W1's 128-wide encoder bakes in about 195-260 ms with
CodinGame's flags on the Dell, and its first turn takes about 415 ms there
through the native launcher (improvement log section 69).

On 2026-09-28 the net r12_M2 (round twelve: data the NNUE engine labelled
itself, and its own self-play) passed the official 90 ms SPRT against
B64_d5M_57ep, the net it replaces:

```text
90 ms: N 504 W 173 D 259 L 72
Penta: 2 / 37 / 95 / 94 / 24
Elo diff: +70.58 +/- 19.66
LLR: +3.026 (H0=0, H1=+5) — PASS
Timeouts: Prev=0 Dev=0
Prev NPS: 14,626,304  Dev NPS: 14,418,304
```

The two CodinGame paste files against each other, 3,000 fixed-length games
through CodinGame's protocol at 90 ms, put the gain at **+52.5 +/- 7.0 Elo**
(W 1203, D 1044, L 753). See section 57 of the improvement log.

On 2026-09-27 the NNUE itself passed the official 90 ms SPRT against the
mate-window freeze, two shards (desktop and laptop) pooled:

```text
90 ms: N 420 W 296 D 106 L 18
Penta: 0 / 1 / 29 / 81 / 99
Elo diff: +276.63 +/- 30.44
LLR: +3.000 (H0=0, H1=+5) — PASS
Timeouts: Prev=0 Dev=0
Prev NPS: 31,197,568  Dev NPS: 15,953,280
```

A 3,000-game fixed-length match of the same binaries (no early stop, openings
disjoint from the SPRT's) puts the gain at **+267.4 +/- 11.9 Elo** (W 2087,
D 766, L 147, 0 timeouts).

It runs at about half to 62% of the old evaluator's nodes per second (51% in
the SPRT header's 1 s start-position NPS, 58-62% in `bench_ab nodes 400 9`,
0.55 of the old paste file's nodes/ms built CodinGame's way) and completes
about one ply less at 90 ms. See section 56 of the improvement log.

Each accepted step, newest first. Elo is against the step before it unless
stated, at 90 ms with the external referee, H0=0 / H1=+5, pentanomial pairs on
the 50,000-position book; the improvement-log section has the full record.

| Date | Step | Result | Log |
| --- | --- | --- | ---: |
| 2026-12-21 | Reduce late moves one ply less at ordering score ≥ 100 | 90 ms vs W1, 1,359–4,932–1,245, +5.26 ± 4.18 Elo, LLR +3.023 PASS, no timeouts | §70 |
| 2026-10-09 | NNUE net r16_x128_l2400_s1601_rs (W1): r14's unscaled checkpoint widened to a 27-128-128-32 encoder, then 2.4G more rows; no opening book | bookless engines: vs r14 20 ms GSPRT [0, 5] H1 at N=2310, +15.20 ± 9.08; at CodinGame compute N=4000, +13.82 ± 5.94; vs its enc64 control C3 H1 at N=10930, +5.12 ± 4.12; ladder below resolution (four W1 agents vs a same-evening r14 control: P2 -0.046, clustered 95% [-0.090, +0.010]; P1 -0.024, 95% [-0.047, +0.003]) | §69 |
| 2026-10-08 | Deep-search second-player opening book (snapshot s5 of the P2 book builder; payload format 2, up to three moves per position) | ladder, second player vs the fixed top 7: 0.207 ± 0.040 (n 75) against 0.063 ± 0.019 with the old book (+0.143 ± 0.044); no second-player book 0.231 ± 0.043; placements #4 32.32, #3 32.69 | §68 |
| 2026-10-07 | ProbCut (depth >= 5, first 3 moves, depth - 4 against beta + 60 pawns) | N=1584, 328-1001-255, +16.0 ± 9.2, LLR +3.03 PASS; +0.42 ply at 90 ms; at CG compute N=2534, +16.3 ± 8.0, LLR +4.15 PASS | §67 |
| 2026-10-04 | NNUE net r14_d5_final_s2_rs: r13w_20 fine-tuned for 600M rows on round thirteen's data and labels with a WDL filter and a power loss, rescaled to r13w_20's eval spread | booked paste builds vs r13w_20, 90 ms: GSPRT [0, 6] accepts H1 at N=4200 (LLR +3.32); fresh openings N=4000, 777-2551-672, +9.1 ± 5.9; Dell at CodinGame compute +12.9 ± 6.4 (N=4000); ladder: no measurable change (#4 33.19, #3 33.30) | §65 |
| 2026-10-01 | NNUE net r13w_20: r12_M2 fine-tuned for 2.4G rows on round thirteen's 80M depth-13 self-play and relabelled data | paste files, 90 ms, N=1000, 321-404-275, +16.0 ± 10.9; 20 ms round robin +16.6 ± 5.3 (N=13000); Dell at CodinGame compute +20.2 ± 12.4 (N=1000); r13w_11 (1.2G rows) +11.8 ± 11.0 / +11.0 / +9.4 the same ways | §64 |
| 2026-09-30 | Futility margins tighten by open squares (no own global threat) | N=3062, 610-1930-522, +9.99 ± 6.79, LLR +3.13 PASS | §59 |
| 2026-09-29 | Speed round thirteen (dead HCE upkeep, forward pass, 8-byte eval cache) + early-game RFP/futility margins | N=3684, 768-2243-673, +8.96 ± 6.31, LLR +3.09 PASS | §58 |
| 2026-09-28 | NNUE net r12_M2: round twelve's self-labelled data and self-play, same architecture | N=504, 173-259-72, +70.58 ± 19.66, LLR +3.03 PASS; paste files, fixed-length N=3000: +52.5 ± 7.0 | §57 |
| 2026-09-27 | NNUE evaluation: the B64_d5M_57ep pattern generator replaces HCE + MiniNet + macro | N=420, 296-106-18, +276.63 ± 30.44, LLR +3.00 PASS (two pooled shards); fixed-length N=3000: +267.37 ± 11.86 | §56 |
| 2026-09-24 | uttt.ai opening book | paired book value vs the round-six engine +72.0 (full-coverage book +26.3), same 500 openings | §54 |
| 2026-09-24 | Inline the remaining CodinGame hot-path calls | +4.6% to +8.7% nodes/ms with CodinGame's flags, tree identical | §52 |
| 2026-09-24 | Mate-window pruning fix (bug fix) | N=13212, +0.26 ± 4.17, LLR +3.05 (H0=-5, H1=0) PASS | §51 |
| 2026-09-24 | Speed rounds ten and eleven, tree identical | N=2748, 818-1234-696, +15.43 ± 9.05, LLR +3.01 PASS, as one bundle vs round nine | §48-49 |
| 2026-09-24 | Build fast under CodinGame's own flags (no `-O`) | 4.9x nodes per move built CodinGame's way; new vs old paste file +163.0 ± 31.7 (N=400) and +160.5 ± 25.2 (N=600) | §47 |
| 2026-09-23 | CJK14 payload repack; first opening book | size only; book +18.8 ± 9.1 head-to-head | §45-46 |
| 2026-09-22 | Round nine: hot-path rewrite, tree identical | N=2366, 723-1048-595, +18.81 ± 10.18, LLR +3.01 PASS (+22% NPS) | §44 |
| 2026-09-14 | Round eight: exact macro-state correction history | N=4672, +29.59 ± 7.63, LLR +3.02 (H0=+20, H1=+25) PASS | §42 |
| 2026-09-13 | Round seven: D16/H8 MiniNet, macro residual, timeout hardening | N=2954, 1100-937-917, +21.55 ± 10.37, LLR +3.11 PASS vs round six | §37-39 |
| 2026-09-12 | Round six | about +25 (direct H0=+30 run stopped at +23.70 ± 10.51), 95 ms | §33-36 |
| 2026-09-10 | Round five | N=1056, +53.72 ± 17.23, LLR +3.00 PASS, 95 ms | §26-32 |

The Dev-vs-Prev SPRT compiles both engines at `-O3`, so it measures the search
and eval but not the CodinGame build; that is why the rows for sections 47 and
52 are CodinGame-built matches and speed measurements instead.

## Layout

- `cpp_impl/global_board.hpp` — board, movegen, make/unmake (shared by tests and SPRT)
- `cpp_impl/crossfish_dev.hpp` / `crossfish_prev.hpp` — search + eval
- `cpp_impl/codingame_nnue.cpp` — readable CodinGame search source
- `cpp_impl/nnue_b64.hpp` / `nnue_b64_net.hpp` — the evaluation: NNUE runtime and generated payload (`tools/nnue_emit_b64_header.py`)
- `cpp_impl/mini_eval_d16.hpp` / `macro_eval.hpp` — the previous MiniNet and macro heads; the macro net is the macro correction history's prior; `d16_helpers.hpp` holds the three MiniNet-header helpers the CG bot keeps
- `cpp_impl/cg_input.cpp` — bundled/minified C++ paste file for the CodinGame IDE (reference and fallback)
- `cpp_impl/cg_input_native.py` — **the live CodinGame submission** (Python 3): the clang build of the same bot in a launcher; built by `tools/cg_native/` (`make cg-native`), recorded in `tools/cg_native/manifest.json`, checked by `tools/test_cg_native.py`
- `cpp_impl/crossfish.cpp` — self-contained HCE CG bot (packing source for MiniNet)
- `cpp_impl/test_bots.cpp` — SPRT / Texel harness
- `cpp_impl/bench_ab.cpp` — deterministic Dev-vs-Prev equivalence and node-count screen (`make -C cpp_impl bench`)
- `cpp_impl/cg_selfcheck.cpp` — checksums the CodinGame port's fixed-depth scores and node counts (and, with `cg-speed`, times them)
- `cpp_impl/engine_selfcheck.cpp` — the same checksum over Dev or Prev, so `make -C cpp_impl port-check` can compare a port with Dev
- `cpp_impl/opening_book.bin` — frozen 50,000-position depth-16-qualified SPRT book
- `cpp_impl/play_book.hpp` / `play_book_data.hpp` — gameplay opening book runtime and payload (the no-book payload since 2026-10-09: `PLAY_BOOK_ENTRIES 0`, from the empty `play_book.txt`); `play_book_*.cpp` are its packer, checker, generator and match tools
- `cpp_impl/mini_eval.hpp` — retired D8/H4 MiniNet, kept for unit tests
- `tools/cg_minify.py` — ice4-style minifier used to build `cg_input.cpp`
- `tools/cg_perf_gate.py`, `tools/cg_gate/Dockerfile` — the CodinGame performance gate CI runs on every pull request; `tools/cg_gate/eval_change.json`, when present, declares an intentional eval-architecture change for it (delete it after merge)
- `tools/cg_speed_check.py`, `tools/speed_ab.py` — nodes-per-move through the real protocol, and repeated paired Dev-vs-Prev timing with a confidence interval
- `tools/nnue_emit_b64_header.py` — the NNUE payload emitter (any encoder width, from the net file), checker (`--check`) and integer reference (`--int-eval`); `cpp_impl/nnue_parity.cpp` (`make -C cpp_impl nnue-parity`) is the runtime's side of that parity check
- `tools/experiments/nnue2/`, `tools/experiments/fast_nnue/` — the NNUE's trainers, and its candidate builds, exactness checks, two-net matches and Linux worker (log §56; each has a README)
- `tools/nnue_*.py` (the rest) — MiniNet and macro-head training and header emitters; `tools/experiments/full_nnue/` archives the rejected per-cell full-NNUE study (log §53)
- `cpp_impl/datagen.cpp`, `tools/eval_*.py`, `tools/nnue_train_blend.py`, `tools/round_robin.py`, `tools/sprt_merge.py`, `tools/sprt_worker.py` — eval data, training and testing tools (log §55, `documentation/eval_data.md`); `tools/experiments/capacity/` holds the architecture probes
- `python_impl/crossfish.py` — original tournament entry; `python_impl/bots.py` has older bots used for backtesting
- `documentation/improvement_log.md` — chronological accepted and rejected engine experiments
- `documentation/hce_and_correction_history.md` — the handcrafted evaluation's features, tables and incremental updates (no longer the search's eval), and the three correction histories
- `documentation/nnue_training_and_implementation.md` — the NNUE's architecture, training, quantization, payload and runtime, and the MiniNet and macro heads before it
- `documentation/eval_data.md` — the eval data pipeline, win-probability trainer, candidate A/B builds, pooled SPRTs and round robins
- `documentation/opening_book.md` — SPRT book selection, binary format, validation, and versioning policy
- `documentation/play_book.md` — the gameplay opening book: the no-book default, design, measurements, regeneration
- `documentation/minification.md` — from readable source to the 100,000-character paste file
- `documentation/native_build.md` — the native submission: toolchain, build, checks, measurements, rules
