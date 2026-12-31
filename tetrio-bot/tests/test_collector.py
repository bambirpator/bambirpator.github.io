import io
import json
import urllib.error
from urllib.parse import parse_qs, urlparse

import pytest

from tetrisbot.api_client import ApiError, ChannelClient
from tetrisbot.replay_collector import Manifest, collect, import_inbox


def record(i, stub=False):
    return {"_id": f"r{i}", "replayid": f"rep{i}", "stub": stub, "ts": f"2026-03-01T00:{i:02d}:00.000Z", "gamemode": "league",
            "p": {"pri": 100 - i, "sec": 0, "ter": i}, "otherusers": [{"username": "Rival"}], "extras": {"result": "victory"}}


class FakeApi:
    """Serves made-up records in pages, the way the API documents it."""

    def __init__(self, records, fail_first=False):
        self.records, self.requests, self.fail = records, [], fail_first

    def __call__(self, request):
        self.requests.append(request)
        if self.fail:
            self.fail = False
            raise urllib.error.HTTPError(request.full_url, 429, "slow down", {"Retry-After": "3"}, None)
        q = parse_qs(urlparse(request.full_url).query)
        start = 0
        if "after" in q:
            start = 1 + next(i for i, r in enumerate(self.records) if ":".join(str(r["p"][k]) for k in ("pri", "sec", "ter")) == q["after"][0])
        page = self.records[start:start + int(q["limit"][0])]
        return io.BytesIO(json.dumps({"success": True, "data": {"entries": page}}).encode())


def client(api, waits=None):
    return ChannelClient(opener=api, sleep=(waits if waits is not None else []).append)


def test_pages_are_followed_without_repeats():
    api = FakeApi([record(i) for i in range(7)])
    assert [r["replayid"] for r in client(api).league_records("Someone", page_size=3)] == [f"rep{i}" for i in range(7)]
    assert len(api.requests) == 3 and "/users/someone/records/league/recent" in api.requests[0].full_url


def test_requests_are_spaced_and_429_is_respected():
    waits = []
    list(client(FakeApi([record(0)], fail_first=True), waits).league_records("x", page_size=5))
    assert 3 in waits and any(0 < w <= 1.2 for w in waits)


def test_api_failure_is_reported():
    c = client(lambda r: io.BytesIO(b'{"success": false, "error": {"msg": "No such user!"}}'))
    with pytest.raises(ApiError, match="No such user"):
        c.user("nobody")


def test_manifest_records_pruned_replays_and_survives_reload(tmp_path):
    m = Manifest(tmp_path, "someone")
    n = collect(client(FakeApi([record(0), record(1, stub=True)])), m, 100, 5)
    assert n == {"listed": 2, "new": 2, "pruned": 1, "available": 1}
    again = Manifest(tmp_path, "someone")
    assert again.entries["rep1"]["pruned"] and again.entries["rep0"]["players"] == ["rival", "someone"]
    assert again.files() == []  # knowing an id is not having the file


def replay_text(names, ts="2026-03-01T00:00:40.000Z", **extra):
    return json.dumps({"id": None, "ts": ts, "users": [{"username": n} for n in names], **extra,
                       "replay": {"rounds": [[{"replay": {"frames": 0, "events": [], "options": {}}}]]}})


def test_import_accepts_only_the_right_player(tmp_path):
    m = Manifest(tmp_path, "someone")
    collect(client(FakeApi([record(0)])), m, 100, 5)
    (m.inbox / "a.ttrm").write_text(replay_text(["Someone", "Rival"]))
    (m.inbox / "b.ttrm").write_text(replay_text(["Other", "Rival"]))
    (m.inbox / "c.ttrm").write_text(replay_text(["Someone", "Rival"], synthetic=True))
    (m.inbox / "d.ttrm").write_text("oops")
    got = {name: (ok, note) for name, ok, note in import_inbox(m)}
    assert got["a.ttrm"] == (True, "rep0")  # matched to the listed record by players and time
    assert not got["b.ttrm"][0] and "someone is not in it" in got["b.ttrm"][1]
    assert not got["c.ttrm"][0] and "simulated" in got["c.ttrm"][1]
    assert not got["d.ttrm"][0]
    assert [f.name for f in m.files()] == ["rep0.ttrm"]
    assert "already imported" in dict((n, x) for n, _, x in import_inbox(m))["a.ttrm"]
