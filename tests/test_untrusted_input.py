"""Input from outside that must not stop or change anything."""
import json
import math
import socket
import time

import pytest

from propagon.twin.feed import Inbox, Report, Track


@pytest.mark.parametrize("bad", [
    b"[" * 60000, b'{"levels": {}, "phone": "a", "time": ' + b"9" * 400 + b"}", b'{"levels": {"x": -80}, "phone": "a", "time": NaN}',
    b'{"levels": {"x": -80}, "phone": "a", "time": Infinity}', b'{"levels": {"x": -80}, "phone": "a", "time": 1, "position": [1e300, 0]}',
    b'{"name": "a", "time": 1, "kind": [1]}', b'{"name": "a", "time": 1, "heading": NaN}', b'{"name": "a", "time": 1, "velocity": [1e300, 0]}'],
    ids=range(8))
def test_receiver_goes_on(bad):
    box = Inbox()
    port = box.listen()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65535)    # macOS sends at most 9216 bytes without this
            for data in (bad, json.dumps(dict(time=1, phone="b", levels=dict(x=-80), position=[1, 2])).encode()):
                s.sendto(data, ("127.0.0.1", port))
            end = time.time() + 10
            while box.received < 1 and time.time() < end:
                time.sleep(0.01)
        assert box.dropped == 1 and [r.phone for r in box.poll()] == ["b"]
    finally:
        box.close()


def test_times_and_kinds():
    for t in (math.nan, math.inf, 1e300):
        with pytest.raises(ValueError):
            Report(t, "a", {})
        with pytest.raises(ValueError):
            Track(t, "a")


@pytest.mark.parametrize("args, open_to_all", [([], (False, False)), (["--public"], (True, True)), (["--gnb", "192.0.2.1"], (False, True))])
def test_zmq_bridge_listens_here_only(monkeypatch, args, open_to_all):
    from propagon.hil import __main__ as cli, stacks
    seen = {}

    class Bridge:
        def __init__(self, *a, **kw):
            seen.update(kw)
            raise KeyboardInterrupt
    monkeypatch.setattr(stacks, "ZmqBridge", Bridge)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["bridge", "zmq", "--channel", "cable", *args])
    assert ("*" in seen["ue_rx"], "*" in seen["gnb_rx"]) == open_to_all
