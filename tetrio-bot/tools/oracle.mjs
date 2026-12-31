// Runs replay rounds through the original engine so the Python port can be checked against it.
// Usage: node oracle.mjs rounds.json result.json   (needs: npm install @haelp/teto@4.2.9)
// Input: [{options, gameid, opponents, events, frames}]
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
const require = createRequire(process.env.TETO_DIR ? process.env.TETO_DIR + "/" : import.meta.url);
const { Engine } = require("@haelp/teto/engine");

const IDS = { z: 1, l: 2, o: 3, s: 4, i: 5, j: 6, t: 7, gb: 8 };
const run = ({ options: o, opponents, events, frames }) => {
  const engine = new Engine({
    multiplayer: { opponents, passthrough: o.passthrough },
    board: { width: o.boardwidth, height: o.boardheight, buffer: 20 },
    kickTable: o.kickset,
    options: { comboTable: o.combotable, garbageBlocking: "combo blocking", clutch: o.clutch,
      garbageTargetBonus: "none", spinBonuses: o.spinbonuses, stock: 0 },
    queue: { minLength: 31, seed: o.seed, type: o.bagtype },
    garbage: {
      cap: { absolute: o.garbageabsolutecap, increase: o.garbagecapincrease, max: o.garbagecapmax,
        value: o.garbagecap, marginTime: o.garbagecapmargin },
      multiplier: { value: o.garbagemultiplier, increase: o.garbageincrease, marginTime: o.garbagemargin },
      boardWidth: o.boardwidth, garbage: { speed: o.garbagespeed, holeSize: o.garbageholesize },
      messiness: { change: o.messiness_change, nosame: o.messiness_nosame, timeout: o.messiness_timeout,
        within: o.messiness_inner, center: o.messiness_center },
      bombs: false, seed: o.seed, rounding: o.roundmode, openerPhase: o.openerphase,
      specialBonus: o.garbagespecialbonus },
    pc: o.allclears ? { garbage: o.allclear_garbage, b2b: o.allclear_b2b } : false,
    b2b: { chaining: o.b2bchaining, charging: o.b2bcharging ? { at: o.b2bcharge_at, base: o.b2bcharge_base } : false },
    gravity: { value: o.g, increase: o.gincrease, marginTime: o.gmargin },
    misc: { movement: { infinite: o.infinite_movement, lockResets: o.lockresets, lockTime: o.locktime, may20G: o.gravitymay20g },
      allowed: { spin180: o.allow180, hardDrop: o.allow_harddrop, hold: o.display_hold, undo: false, retry: false },
      infiniteHold: o.infinite_hold, stride: false, date: new Date() },
    handling: o.handling,
  });
  const locks = [];
  const board = () => {
    const rows = engine.board.state.map((r) => r.map((c) => (c ? IDS[c.mino] : 0)));
    while (rows.length && rows.at(-1).every((c) => !c)) rows.pop();
    return rows;
  };
  engine.events.on("falling.lock", (res) => locks.push({
    piece: res.mino, lines: res.lines, spin: res.spin, attack: res.rawGarbage.reduce((a, b) => a + b, 0),
    surge: res.surge, dug: res.garbageCleared, combo: engine.stats.combo, b2b: engine.stats.b2b,
    sent: engine.stats.garbage.sent, next: engine.falling.symbol, held: engine.held, board: board(),
    topout: res.topout, incoming: engine.garbageQueue.size, frame: engine.frame,
  }));
  let i = 0;
  const trace = [];
  while (engine.frame < frames && !locks.at(-1)?.topout) {
    const now = [];
    while (i < events.length && events[i].frame <= engine.frame) now.push(events[i++]);
    engine.tick(now);
    const f = engine.falling;
    trace.push([f.location[0], Math.round(f.location[1] * 1e4) / 1e4, f.rotation]);
  }
  return { locks, trace, pieces: engine.stats.pieces, lines: engine.stats.lines, garbage: engine.stats.garbage };
};
writeFileSync(process.argv[3], JSON.stringify(JSON.parse(readFileSync(process.argv[2], "utf8")).map(run)));
