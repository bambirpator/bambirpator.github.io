"""Keeps the replay manifest and imports replay files supplied by hand."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .api_client import ChannelClient
from .replay_parser import ReplayFormatError, load

WHY_MANUAL = """\
The public API lists replay ids but has no documented way to download replay files, and this
project does not use undocumented or logged-in routes. To add a replay:
  1. Open its link below in TETR.IO (replays marked "pruned" no longer exist).
  2. Save it from the replay screen as a .ttrm file.
  3. Put the file in {inbox} and run: python -m tetrisbot import"""


class Manifest:
    """data/manifest.json: one entry per known replay."""

    def __init__(self, data: Path, username: str):
        self.path, self.username = data / "manifest.json", username
        self.inbox, self.store = data / "inbox", data / "replays"
        for d in (self.inbox, self.store):
            d.mkdir(parents=True, exist_ok=True)
        self.entries: dict[str, dict] = json.loads(self.path.read_text())["replays"] if self.path.exists() else {}

    def save(self) -> None:
        body = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "replays": self.entries}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(body, indent=1, sort_keys=True))
        temporary.replace(self.path)

    def files(self) -> list[Path]:
        """Imported files that contain the configured player."""
        return [self.store / e["file"] for e in self.entries.values()
                if e.get("file") and self.username in e["players"]]


def collect(client: ChannelClient, manifest: Manifest, page_size: int, max_pages: int) -> dict:
    """Records the player's recent league replays. Downloads nothing."""
    added = pruned = total = 0
    for r in client.league_records(manifest.username, page_size, max_pages):
        total += 1
        known = manifest.entries.setdefault(r["replayid"], {})
        added += not known
        pruned += bool(r.get("stub"))
        opponents = [u["username"].lower() for u in r.get("otherusers") or []]
        known.update(ts=r["ts"], gamemode=r.get("gamemode"), pruned=bool(r.get("stub")),
                     players=sorted({manifest.username, *opponents}), result=(r.get("extras") or {}).get("result"),
                     link=f"https://tetr.io/#R:{r['replayid']}")
    manifest.save()
    return {"listed": total, "new": added, "pruned": pruned, "available": total - pruned}


def _match(manifest: Manifest, raw: dict, players: set[str]) -> str | None:
    """Finds the listed replay a file belongs to, by id or else by players and time."""
    if raw.get("id") in manifest.entries:
        return raw["id"]
    try:
        when = datetime.fromisoformat(str(raw.get("ts")).replace("Z", "+00:00"))
    except ValueError:
        return None
    near = [(abs((datetime.fromisoformat(e["ts"].replace("Z", "+00:00")) - when).total_seconds()), key)
            for key, e in manifest.entries.items() if e.get("ts") and set(e["players"]) == players]
    return min(near)[1] if near and min(near)[0] < 300 else None


def player_names(raw: dict) -> set[str]:
    names = {u.get("username") for u in raw.get("users") or []}
    names |= {p.get("username") for p in raw["replay"].get("leaderboard") or []}
    return {n.lower() for n in names if n}


def import_file(manifest: Manifest, path: Path, allow_synthetic: bool = False) -> tuple[bool, str]:
    try:
        raw = load(path)
    except ReplayFormatError as e:
        return False, str(e)
    players = player_names(raw)
    if raw.get("synthetic") and not allow_synthetic:
        return False, "simulated game, not a human replay"
    if manifest.username not in players:
        return False, f"{manifest.username} is not in it (players: {', '.join(sorted(players)) or 'none listed'})"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for key, e in manifest.entries.items():
        if e.get("sha256") == digest:
            return False, f"already imported as {key}"
    key = _match(manifest, raw, players) or str(raw.get("id") or digest[:16])
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in key) + ".ttrm"
    shutil.copyfile(path, manifest.store / name)
    manifest.entries.setdefault(key, {"ts": raw.get("ts"), "gamemode": raw.get("gamemode"), "pruned": None}).update(
        players=sorted(players), file=name, sha256=digest, rounds=len(raw["replay"]["rounds"]),
        imported=datetime.now(timezone.utc).isoformat(timespec="seconds"), original_name=path.name)
    return True, key


def import_inbox(manifest: Manifest, allow_synthetic: bool = False) -> list[tuple[str, bool, str]]:
    out = []
    for path in sorted([*manifest.inbox.glob("*.ttrm"), *manifest.inbox.glob("*.json")]):
        out.append((path.name, *import_file(manifest, path, allow_synthetic)))
    manifest.save()
    return out
