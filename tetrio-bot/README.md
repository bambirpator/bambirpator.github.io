# Humanlike TETR.IO bot

Learns to place pieces the way one TETR.IO player does, from that player's replays. The goal is similarity, not strength.

**Current state:** real replays are rebuilt and verified, and their play can be described with the `style` command. No model has been trained on a real player yet; that needs more replays.

It runs offline only. Nothing here connects to a TETR.IO game, and it must not be used in live play.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Use

Set `player.username` in `config.toml` first. Run everything from this folder.

| Step | Command | Result |
|---|---|---|
| 1. List replays | `python -m tetrisbot collect` | Match list from the public API, with a link to each replay that still exists |
| 2. Add files | Save replays from TETR.IO as `.ttrm` into `data/inbox/`, then `python -m tetrisbot import` | Files containing the player are stored and added to `data/manifest.json` |
| 3. Check one | `python -m tetrisbot inspect data/replays/<file>.ttrm` | Rebuilt boards, and whether they match the replay's own statistics |
| 4. Build dataset | `python -m tetrisbot dataset` | `data/dataset.npz`; replays that fail the check are left out and listed |
| 5. Train | `python -m tetrisbot train` | Checkpoints, logs and loss graphs in `runs/<player>/` |
| 6. Evaluate | `python -m tetrisbot evaluate` | `evaluation.md`, on replays not used for training |
| 7. Describe style | `python -m tetrisbot style` | `style.md`: results and habits of the player and each opponent. Needs only step 2 |
| 8. Use the bot | `python -m tetrisbot suggest examples/position.json` or `python -m tetrisbot play --show` | One move with its likelihood and timing, or a full offline game |

Step 1 is optional. Files can go straight into `data/inbox/`.

**Why step 2 is manual:** the public API gives replay ids but documents no way to download the files. This project does not use undocumented or logged-in routes.

**How many replays:** aim for 50 or more. Three is the minimum the split accepts, and the evaluation warns when there are fewer than 10 held-out replays.

## Tests

```bash
python -m pytest -q
```

The comparison with the reference engine needs Node and is skipped without it. To include it:

```bash
npm install --prefix /tmp/teto @haelp/teto@4.2.9
```

```bash
TETO_DIR=/tmp/teto python -m pytest -q tests/test_engine_vs_reference.py
```

## Files

| File | Purpose |
|---|---|
| `api_client.py`, `replay_collector.py` | Public API, manifest, importing files |
| `tetris_engine.py`, `pathfinder.py` | Game rules, every reachable placement, and the keys to reach one |
| `replay_parser.py` | Replays inputs through the engine and checks the outcome |
| `state_encoder.py`, `dataset.py` | Model inputs, examples, split by whole replay |
| `model.py`, `train.py` | Networks, training, checkpoints |
| `policies.py`, `evaluate.py`, `style.py` | Baselines, scores, habits |
| `bot.py`, `__main__.py` | The bot and the command line |
| `synthetic.py` | Simulated games, for tests only |

See [DESIGN.md](DESIGN.md) for how it works and what is still uncertain. The engine is ported from `@haelp/teto` (MIT, see `tetrisbot/ENGINE_LICENSE.txt`).
