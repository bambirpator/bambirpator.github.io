# League bot tuning

The bot in `tetris.html` picks placements the way people did in real replays. `BRAIN` holds the fitted weights. To refit it after importing more replays, run from `tetrio-bot/` (needs Playwright for Node):

```bash
python tools/league/decisions.py work && node tools/league/features.js ../tetris.html work && python tools/league/fit.py work
```

This prints how well held-out rounds are predicted and writes `work/brain.json`, which replaces the value of `BRAIN`. If `weigh()` changes, refit.

To compare full bot games with the people in the replays:

```bash
node tools/league/compare.js ../tetris.html work 8
```

`HEAT` and `PLAN` were set by hand from that comparison. The current weights come from 2 replays: 3,732 placements by three SS-rank players, pooled, so this is not any one player's style.
