"""Saved peer sets, so repeated valuations of a ticker compare it with the same companies.

A small JSON file {ticker: [peers]}: peer_sets.json in the project root, or $FUNDAMENTALS_PEER_SETS. It is meant to be
read and edited by hand; delete an entry to have the valuation agent choose again.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)
ENV_VAR = "FUNDAMENTALS_PEER_SETS"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "peer_sets.json"
_LOCK = threading.Lock()


class PeerStore:
    def __init__(self, path: Optional[Path | str] = None):
        self.path = Path(path or os.environ.get(ENV_VAR) or DEFAULT_PATH)

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not all(isinstance(v, list) for v in data.values()):
            raise ValueError(f"{self.path}: expected an object of ticker -> list of peers")
        return data

    def get(self, ticker: str) -> Optional[list[str]]:
        """The saved peers (upper case), or None. A broken file raises rather than being silently replaced."""
        with _LOCK:
            peers = self._read().get(ticker)
        return [str(p).strip().upper() for p in peers] if peers else None

    def save(self, ticker: str, peers: list[str]) -> None:
        """Save the first set for a ticker; an existing entry is never overwritten."""
        with _LOCK:
            data = self._read()
            if ticker in data:
                return
            data[ticker] = list(peers)
            tmp = self.path.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError as exc:                       # saving is a convenience: never fail the valuation over it
                logger.warning("could not save the peer set to %s: %s", self.path, exc)
