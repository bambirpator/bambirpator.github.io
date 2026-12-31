"""Client for the public TETRA CHANNEL API (https://tetr.io/about/api).

It serves match metadata only. A record's `replayid` names a replay, and `stub` says
whether the replay has been pruned, but no documented endpoint returns the replay itself.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Iterator


class ApiError(RuntimeError):
    pass


class ChannelClient:
    def __init__(self, base: str = "https://ch.tetr.io/api/", delay: float = 1.2, opener=None, sleep=time.sleep):
        self.base, self.delay = base, delay
        self._open = opener or (lambda request: urllib.request.urlopen(request, timeout=30))
        self._sleep = sleep
        self._last = 0.0
        # One session id sends every request to the same cache worker, so pages are consistent.
        self._headers = {"User-Agent": "tetrisbot-replay-index/1.0", "X-Session-ID": uuid.uuid4().hex}

    def get(self, path: str, **query) -> dict:
        url = self.base + path
        query = {k: v for k, v in query.items() if v is not None}
        if query:
            url += "?" + urllib.parse.urlencode(query)
        for attempt in range(4):
            wait = self._last + self.delay - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            try:
                with self._open(urllib.request.Request(url, headers=self._headers)) as response:
                    body = json.loads(response.read())
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise ApiError(f"HTTP {e.code} from {url}") from e
                self._sleep(float(e.headers.get("Retry-After") or 5 * 2 ** attempt))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                raise ApiError(f"could not read {url}: {e}") from e
        if not body.get("success"):
            raise ApiError((body.get("error") or {}).get("msg", "the API reported a failure") + f" ({url})")
        return body["data"]

    def user(self, username: str) -> dict:
        return self.get("users/" + urllib.parse.quote(username.lower()))

    def league_records(self, username: str, page_size: int = 100, max_pages: int = 20) -> Iterator[dict]:
        """Recent league records, newest first."""
        after, seen = None, set()
        for _ in range(max_pages):
            data = self.get(f"users/{urllib.parse.quote(username.lower())}/records/league/recent",
                            limit=page_size, after=after)
            entries = data.get("entries") or []
            fresh = [e for e in entries if e["_id"] not in seen]
            yield from fresh
            seen.update(e["_id"] for e in fresh)
            if len(entries) < page_size or not fresh:
                return
            p = entries[-1]["p"]
            after = f"{p['pri']}:{p['sec']}:{p['ter']}"
