"""Premiere Pro through the Luigi bridge (B3).

The bridge is a hidden CEP extension, `com.luigi.bridge`, installed by hand on the machine (decision D8: only the
client and checks live in the repo). It starts with Premiere, listens on 127.0.0.1:7781 and needs the token in
`~/Library/Application Support/Luigi/premiere_bridge_token` (Windows: `%APPDATA%/Luigi/premiere_bridge_token`).

    bridge.py    the client: available(), jsx(code)
    jsx.py       ExtendScript snippets (JSON out, inspect, import, caption track, relink, levels, export, ripple)
    edits.py     the maths and checks behind each edit (ripple plan, audio layout before relink), testable without Premiere
    premiere.py  the edits an editor would make, run through the bridge

Luigi never quits Premiere and never answers its dialogs: a call that blocks on a dialog times out and is reported.
"""
from .bridge import BridgeError, BridgeUnavailable, available

__all__ = ["BridgeError", "BridgeUnavailable", "available"]
