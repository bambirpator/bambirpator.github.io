"""Dataset, models, evaluation and bot, end to end on a few simulated games."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tetrisbot import dataset as D
from tetrisbot import evaluate, style
from tetrisbot.bot import ImitationBot, play, read_state
from tetrisbot.model import Batcher, CandidateModel, DirectModel, group_log_softmax, load_checkpoint, placement_log_probs
from tetrisbot.policies import RandomPolicy, live_batcher
from tetrisbot.replay_parser import parse
from tetrisbot.state_encoder import BOARD_FEATURES, board_features, rows_to_masks
from tetrisbot.synthetic import Style, make_replay
from tetrisbot.tetris_engine import all_candidates
from tetrisbot.train import train_all


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    folder = tmp_path_factory.mktemp("replays")
    files = []
    for seed in range(1, 6):
        raw = make_replay([Style(hold_bonus=1), Style()], seed, rounds=1, max_frames=900)
        files.append(folder / f"{seed}.ttrm")
        files[-1].write_text(json.dumps(raw))
    return files


@pytest.fixture(scope="module")
def ds(replays):
    return D.build(replays, "synthetic_a", .2, .2, 1, allow_synthetic=True, workers=2)


@pytest.fixture(scope="module")
def run(ds, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    cfg = SimpleNamespace(model=SimpleNamespace(channels=8, hidden=32, dropout=0.0),
                          train=SimpleNamespace(seed=1, epochs=2, patience=2, batch_size=32, learning_rate=2e-3,
                                                weight_decay=.01, max_candidates=8))
    train_all(ds, cfg, out, log=lambda *_: None)
    cfg.train.epochs = 15  # timing is quick to train, and an untrained pace is far too slow to play
    train_all(ds, cfg, out, log=lambda *_: None, only={"timing"})
    return out


def test_features_of_a_known_board():
    rows = ["X........X", "XX.XXXXXXX", "X..XXXXXXX"]  # top first
    masks = rows_to_masks([sum(1 << x for x, c in enumerate(r) if c == "X") for r in reversed(rows)])
    f = dict(zip(BOARD_FEATURES, board_features(masks)[0]))
    assert [f[f"height_{c}"] for c in range(10)] == [3, 2, 0, 2, 2, 2, 2, 2, 2, 3]
    assert f["holes"] == 1 and f["well_depth"] == 2 and f["well_column"] == 2 and f["ready_rows"] == 1


def test_whole_replays_stay_in_one_split(ds):
    owner = {}
    for r, s in zip(ds.a["replay"], ds.a["split"]):
        assert owner.setdefault(r, s) == s
    assert set(owner.values()) == {0, 1, 2}


def test_simulated_games_need_permission(replays):
    with pytest.raises(D.DatasetError, match="simulated"):
        D.build(replays, "synthetic_a", .2, .2, 1, workers=1)


def test_unverified_replays_never_reach_training(replays, tmp_path):
    bad = []
    for f in replays:
        raw = json.loads(f.read_text())
        raw["replay"]["rounds"][0][0]["replay"]["results"]["stats"]["lines"] += 1
        bad.append(tmp_path / f.name)
        bad[-1].write_text(json.dumps(raw))
    with pytest.raises(D.DatasetError, match="no replay passed verification"):
        D.build(bad, "synthetic_a", .2, .2, 1, allow_synthetic=True, workers=2)


def test_corrupt_labels_are_caught(ds):
    bad = D.Dataset({**ds.a, "target": (ds.a["target"] + 1) % np.diff(ds.a["offset"])}, ds.meta)
    with pytest.raises(D.DatasetError, match="do not lead to the next recorded board"):
        D.validate(bad, .99)


@pytest.mark.parametrize("kind", [DirectModel, CandidateModel])
def test_probabilities_sum_to_one(ds, kind):
    b = Batcher(ds).full(np.arange(12))
    logp = placement_log_probs(kind(8, 32).eval(), b)
    assert torch.allclose(torch.zeros(12).index_add(0, b["owner"], logp.exp()), torch.ones(12), atol=1e-4)


def test_thinned_candidates_keep_the_loss_scale(ds):
    """With equal scores, sampling with its correction gives the same loss as using every candidate."""
    batcher, items = Batcher(ds), np.arange(20)
    n = ds.a["offset"]
    b = batcher.training(items, 6, np.random.default_rng(0))
    group = b["owner"] * 2 + b["c_hold"].long()
    thin = -group_log_softmax(b["c_boost"], group, 40)[b["label"]]
    full = [np.log((ds.a["c_hold"][n[i]:n[i + 1]] == ds.a["c_hold"][n[i] + ds.a["target"][i]]).sum()) for i in items]
    assert np.allclose(thin.numpy(), full, atol=1e-4)
    assert (b["c_square"][b["label"]] == batcher.moves(n[items] + ds.a["target"][items], np.arange(20))["c_square"]).all()


def test_live_positions_encode_like_the_dataset(ds, replays):
    """The bot must see a position exactly as training did."""
    parsed = parse(json.loads(replays[0].read_text()))
    n = [r["replay"] for r in ds.meta["replays"]].index(parsed.replay_id)
    me, rival = parsed.rounds[0]
    stored = np.flatnonzero((ds.a["replay"] == n) & ds.a["is_target"])
    for i, p in list(zip(stored, me.placements))[5:25]:
        state = {"board": p.before, "current": p.current, "held": p.held, "preview": p.preview,
                 **D.situation(p, rival.height_at(p.spawn_frame))}
        live = live_batcher([state], [all_candidates(p.before, p.current, p.held, p.preview, p.can_hold)])
        for key in ("board", "garbage", "pieces", "context"):
            assert (live.a[key][0] == ds.a[key][i]).all(), key
        assert (live.a["c_after"] == ds.a["c_after"][ds.candidates(i)]).all()


def test_tied_scores_are_not_counted_as_hits(ds):
    batcher, items = Batcher(ds), ds.select("test", True)
    s = evaluate.Scored(ds, batcher, items, RandomPolicy().log_probs(batcher, items))
    assert s.agree()["placement"].mean() < .1


def test_reports_say_the_data_is_simulated(ds, run):
    result = evaluate.evaluate(ds, run, 100)
    games = evaluate.sequence_similarity(ds, run, 1)
    text = evaluate.write_report(result, games, run).read_text()
    assert "SIMULATED" in text and "Whole games" in text
    text = style.write_report(ds, run / "style.md", 100).read_text()
    assert "Simulated" in text and "synthetic_b" in text  # opponents get their own column
    for name in ("candidate", "direct", "timing", "population"):
        assert (run / f"{name}.csv").exists() and (run / f"{name}.png").stat().st_size > 5000


def test_bot_handles_a_new_position_and_plays(run):
    bot = ImitationBot(run, seed=3)
    state = {"board": ["G.........", "XX.XXXXXXX", "X..XXXXXXX"], "current": "t", "hold": "i", "queue": ["o", "s", "z", "l", "j"]}
    picks = [bot.decide(read_state(state)) for _ in range(12)]
    assert all(p.keys[-1] == "hardDrop" and 0 <= p.first_input_frames <= p.total_frames for p in picks)
    assert len({(p.piece, p.cells) for p in picks}) > 1  # it samples, it does not repeat one answer
    game = play(bot, seconds=15, seed=2, garbage_per_minute=20)
    log = []
    decide, bot.decide = bot.decide, lambda state: log.append(decide(state)) or log[-1]
    timed = play(bot, seconds=15, seed=4)["placements"]
    late = [p.frame - p.spawn_frame - d.total_frames for p, d in zip(timed, log)]
    assert np.median(late) < 1.5  # keys go out when the timing model asked, not later
    assert game["pieces"] > 10 and game["plans_missed"] <= game["pieces"] * .1


def test_outdated_checkpoints_are_explained(run, tmp_path):
    old = torch.load(run / "timing.pt", weights_only=True)
    torch.save({**old, "layout": [1]}, tmp_path / "timing.pt")
    with pytest.raises(ValueError, match="train again"):
        load_checkpoint(tmp_path / "timing.pt")


@pytest.mark.parametrize("change, message", [({"board": ["XXX"]}, "10 characters"), ({"current": "q"}, "pieces must be"),
                                             ({"board": ["X" * 10]}, "full row")])
def test_bad_positions_are_explained(change, message):
    with pytest.raises(ValueError, match=message):
        read_state({"board": ["." * 10], "current": "t", "queue": ["i"], **copy.deepcopy(change)})
