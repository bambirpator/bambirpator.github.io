# Design

## Pipeline

```
public API ──> manifest ──┐
                          ├─> parser + engine ──> verified boards ──> dataset ──> models ──> evaluation
.ttrm files (by hand) ────┘        │                                     │                        │
                          rejected if it does                      split by whole            style report,
                          not match the file                          replay                 offline bot
```

## What a replay contains

A `.ttrm` stores inputs, not boards: key presses with sub-frame times, garbage messages, the seed and the player's handling settings. Boards have to be rebuilt by running those inputs through an engine with the same rules. The layout used here comes from the published typings of `@haelp/teto` 4.2.9.

Each file also stores the game's own totals. The parser compares its rebuild with them:

- **Must match:** pieces, lines, holds, every kind of clear and spin, longest combo and back-to-back, attack, garbage rows cleared, and any board or queue snapshot in the file.
- **Reported only:** inputs, garbage sent and received. The rebuilt counts of inputs and garbage received are sometimes slightly higher than the file's.

A player's round that fails, or has nothing to check against, is rejected. The dataset builder accepts only verified rounds, so training cannot start on a broken rebuild.

## How the engine was tested

- Random key presses and simulated games were run through this engine and through `@haelp/teto`. Every lock (board, lines, spin, attack, combo, back-to-back, garbage) and the piece position on every frame matched.
- The fast placement search gives the same results as a plain exhaustive search on 120 random boards.

This shows the port is faithful to the reference. Whether it matches the real game is tested by real replays: the first two league replays (15 rounds, 30 player-rounds, two opponents) pass every required check.

## Two ways to imitate placement

| | A. Direct | B. Candidate scoring |
|---|---|---|
| Method | Scores every rotation, row and column from the current position | Scores the board each legal placement would leave |
| Advantages | One pass, no engine needed to train | Cannot pick an impossible move; sees consequences; learns from fewer games |
| Limits | Has to learn the rules from examples | Needs an exact engine; slower |

Both have a separate hold head. In B it also sees how good the options with and without holding are.

Result on **simulated** games (about 5,600 training decisions, 6 held-out replays; surprise is lower-is-better):

| | Same move | Hold | Surprise |
|---|---|---|---|
| Random legal move | 2.5% | 56.5% | 3.73 |
| Heuristic | 56.3% | 72.6% | 2.20 |
| A. Direct | 40.1% | 58.6% | 1.87 |
| B. Candidate | 70.9% | 84.2% | 0.82 |
| The simulated player's own rule (best possible) | 75.9% | | 0.76 |

A also put 43% of its probability on impossible moves before masking. B is therefore the default. These numbers test the pipeline and predict nothing about a real player, whose choices will not follow a simple rule.

## Telling style from ordinary play

1. **General strategy:** what the heuristic already predicts.
2. **Shared patterns:** what a network trained on the opponents in the same replays predicts.
3. **Individual style:** what is left. The report claims it only when the player's model wins on the player's held-out moves *and* loses to the opponents' model on the opponents' moves. The second half matters because a model that wins everywhere is just better trained.

This was tested with planted styles. When the simulated player had their own style, the pipeline found it. When player and opponents were identical, it reported no difference.

`style.md` compares 25 habits (wells, holes, spins, holds, combos, pressure, pace) with intervals that resample whole replays (or rounds, with fewer than 10 replays) and allow for testing many habits at once. It also lists results and habits for each opponent.

## Humanlike imperfection

No random mistakes are added. The bot samples from the learned distribution, with a temperature fitted on validation replays, so it errs where the player's own choices vary. A separate model samples time to the first key and time per piece, given the position, the move and recent pace.
In a one-minute simulated test the bot averaged 24.6 frames per piece and its player 23.0, which is within sampling noise.

## Known uncertainties

- **Few real replays so far.** Two have been parsed. Situations they do not contain are still untested.
- **Replays expire.** On 31 December 2026 the API listed 2,000 league matches for the configured player and only 46 still had a replay. Save files promptly, and run `collect` again after new games.
- **Older replays.** Garbage rules changed on 6 May 2025. Earlier replays are rejected.
- **Spin after a sideways move.** The reference engine keeps a spin when the piece then slides; the game may not. The parser tries both and keeps the one that fits the file's totals. The first two replays fit either way.
- **Unsupported rules** (other bags, boards or kick sets) are rejected by name.
- **Key presses are simplified.** The bot copies which move and when, not the player's finesse or key rhythm.
- **Opponents are a narrow sample.** Ranked opponents are of similar rank, so "shared" means common at that level.
- **Whole games drift.** Small errors add up, so the whole-game comparison is harsher than the per-move one.
