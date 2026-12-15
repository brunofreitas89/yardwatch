"""Console + rotating-file logging (stdlib only).

Console: human-readable. File: one `key=value` record per line, easy to grep
(e.g. `grep 'msg="trigger' logs/yardwatch.log`).
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


class KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage().replace('"', "'").replace("\n", " | ")
        line = (
            f'ts={self.formatTime(record, "%Y-%m-%dT%H:%M:%S")}.{int(record.msecs):03d} '
            f'level={record.levelname} logger={record.name} msg="{msg}"'
        )
        if record.exc_info:
            exc = self.formatException(record.exc_info).replace('"', "'").replace("\n", " | ")
            line += f' exc="{exc}"'
        return line


def setup_logging(folder: Path, level: str = "INFO", max_bytes: int = 5_000_000, backup_count: int = 5) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "yardwatch.log"

    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
    root.addHandler(console)

    file_handler = RotatingFileHandler(log_path, maxBytes=max_bytes, backupCount=backup_count)
    file_handler.setFormatter(KeyValueFormatter())
    root.addHandler(file_handler)

    # Third-party libraries are chatty at INFO.
    for noisy in ("ultralytics", "PIL", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_path
