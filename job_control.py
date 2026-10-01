"""Small, credential-free progress protocol and cooperative cancellation marker."""
from __future__ import annotations

import json
from pathlib import Path
import re


EVENT_PREFIX = '@@SUBTITLE_EVENT@@'
_events = False
_cancel_file: Path | None = None


def configure(*, events: bool, cancel_file: Path | None, tool_root: Path) -> None:
    global _events, _cancel_file
    _events, _cancel_file = events, None
    if cancel_file is not None:
        candidate = cancel_file.absolute()
        allowed = (tool_root / '.work' / 'gui').resolve()
        if not allowed.is_relative_to(tool_root.resolve()) or candidate.parent.resolve() != allowed \
                or not re.fullmatch(r'[0-9a-f]{32}\.cancel', candidate.name):
            raise ValueError('取消标记必须位于工具的 .work/gui 目录内。')
        _cancel_file = candidate


def check_cancel() -> None:
    if _cancel_file is not None and _cancel_file.exists():
        raise KeyboardInterrupt


def emit(kind: str, **data) -> None:
    if _events:
        print(EVENT_PREFIX + json.dumps({'type': kind, **data}, ensure_ascii=False), flush=True)


def stage(name: str, message: str, *, job_dir: Path | None = None, skipped: list[str] | None = None,
          local_input: Path | None = None) -> None:
    check_cancel()
    data = {'stage': name, 'message': message}
    if job_dir is not None:
        data['job_dir'] = str(job_dir)
    if skipped:
        data['skipped'] = skipped
    if local_input is not None:
        data['local_input'] = str(local_input)
    emit('stage', **data)


def progress(name: str, current: float, total: float | None, unit: str) -> None:
    check_cancel()
    emit('progress', stage=name, current=current, total=total, unit=unit)
