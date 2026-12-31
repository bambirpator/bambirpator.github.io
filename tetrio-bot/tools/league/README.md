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

`RANKS.SS` and `PLAN` were set by hand from that comparison. The current weights come from 2 replays: 3,732 placements by three SS-rank players, pooled, so this is not any one player's style.

## Ranks

`RANKS` in `tetris.html` turns the SS-rank model into bots from A- to U. Only the SS model comes from replays; the other ranks are estimates, set by hand until equal bots playing each other come close to TETR.IO's published averages for that rank (`RANK_AVERAGES`, from `https://ch.tetr.io/api/labs/league_ranks`). To check them:

    node tools/league/ranks.js ../tetris.html 100

The ± is the uncertainty of each average. Garbage cleared per piece (`DS/P`) varies most: it takes about 400 games per rank, or some 9 minutes for all of them, to know it to 2 or 3%.

`leave` and `worry` set when a bot digs: it puts garbage off while its stack is low and digs itself out as the stack nears `worry`. In the replays, people put an I piece into an open garbage well 97% of the time or more once they are 11 rows high.
