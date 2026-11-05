import json
import logging

from backend.core.clock import IST
from backend.core.logging_setup import setup_logging


def test_jsonl_log_lines_are_timestamped_in_ist_not_utc(tmp_path):
    log = setup_logging("test_ist_logging", tmp_path)
    log.info("hello", extra={"data": {"x": 1}})
    for h in logging.getLogger().handlers:
        h.flush()
    line = (tmp_path / "test_ist_logging.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["ts"].endswith("+05:30")   # IST offset, not "+00:00"

    from datetime import datetime
    now_ist = datetime.now(IST)
    logged = datetime.fromisoformat(payload["ts"])
    assert abs((now_ist - logged).total_seconds()) < 5
