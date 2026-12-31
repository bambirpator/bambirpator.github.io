"""The Python engine must match the open-source TypeScript engine exactly."""
import pytest

from conftest import random_round, run_oracle
from tetrisbot.synthetic import Style, play_round
from tetrisbot.tetris_engine import Engine


def simulated_rounds():
    """Games by a simulated player that clears lines, spins and trades garbage."""
    spinner = Style(spin_bonus=9, weights={"holes": -4, "bumpiness": -.5, "mean_height": -2, "t_slots": 6,
                                           "row_transitions": -.3, "column_transitions": -.5})
    quads = Style(well_column=9, well_bonus=2)
    for seed in range(11):
        rules = {"messiness_nosame": bool(seed % 2), "messiness_inner": .1 * (seed % 3), "garbagemargin": 900,
                 "garbageincrease": .1, "handling": {"arr": 0, "das": 6, "dcd": 0, "sdf": 41, "safelock": False,
                                                     "cancel": False, "may20g": True, "irs": "off", "ihs": "off"}}
        for p in play_round([spinner, quads], seed, max_frames=2400, options=rules):
            r = p["replay"]
            yield {"options": r["options"], "opponents": [3 - r["options"]["gameid"]], "events": r["events"],
                   "frames": r["frames"]}


@pytest.fixture(scope="module")
def pairs():
    rounds = [random_round(seed) for seed in range(120)] + list(simulated_rounds())
    return list(zip(rounds, run_oracle(rounds)))


def replay(rnd):
    locks, trace, i = [], [], 0
    engine = Engine(rnd["options"], on_lock=lambda p: locks.append((p, engine.held, engine.falling.piece,
                                                                    engine.garbage.size, engine.stats["sent"])))
    events = rnd["events"]
    while engine.frame < rnd["frames"] and not (locks and locks[-1][0].topped_out):
        now = []
        while i < len(events) and events[i]["frame"] <= engine.frame:
            now.append(events[i])
            i += 1
        engine.tick(now)
        f = engine.falling
        trace.append([f.x, f.y, f.r])
    return engine, locks, trace


def test_every_lock_and_frame_matches(pairs):
    total = clears = spins = dug = 0
    for seed, (rnd, want) in enumerate(pairs):
        engine, locks, trace = replay(rnd)
        assert len(locks) == len(want["locks"]), f"seed {seed}"
        for n, ((p, held, nxt, incoming, sent), w) in enumerate(zip(locks, want["locks"])):
            rows = [r for r in p.after.cells]
            while rows and not any(rows[-1]):
                rows.pop()
            got = dict(piece=p.piece, lines=p.lines, spin=p.spin, attack=p.attack, surge=p.surge,
                       dug=p.garbage_cleared, combo=p.combo, b2b=p.b2b, sent=sent, next=nxt, held=held,
                       board=rows, topout=p.topped_out, incoming=incoming, frame=int(p.frame))
            w = {k: w[k] for k in got}
            w["topout"] = bool(w["topout"])
            assert {**got, "frame": 0} == {**w, "frame": 0}, f"seed {seed} lock {n}"
            total += 1
            clears += p.lines > 0
            spins += p.spin != "none"
            dug += p.garbage_cleared
        for frame, (a, b) in enumerate(zip(trace, want["trace"])):
            assert a[0] == b[0] and a[2] == b[2] and abs(a[1] - b[1]) < 1e-3, f"seed {seed} frame {frame}"
    assert total > 2500 and clears > 500 and spins > 30 and dug > 100  # the comparison must have covered something
    print(f"{total} locks, {clears} clears, {spins} spins, {dug} garbage rows cleared")
