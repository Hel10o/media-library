"""Read recognition progress without sending native transcript text to the UI."""
from __future__ import annotations

import codecs
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Callable


_ANSI = re.compile(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))')
_NUMBER = r'\d+(?:\.\d+)?'
_PROGRESS = re.compile(
    rf'^\s*({_NUMBER})%\s*\|\s*({_NUMBER})/({_NUMBER})\s*\|'
)
_MAX_FRAME = 131072
_POLL_SECONDS = 0.2


def _progress_frame(frame: str) -> tuple[float, float] | None:
    match = _PROGRESS.match(_ANSI.sub('', frame))
    if match is None:
        return None
    percentage, current, total = (float(value) for value in match.groups())
    if not all(math.isfinite(value) for value in (percentage, current, total)) \
            or not 0 <= percentage <= 100 or current < 0 or total <= 0:
        return None
    return current, total


def _stop_owned_process(process: subprocess.Popen) -> None:
    """Stop this task's live process; never target other processes by image name."""
    if process.poll() is not None:
        return
    if os.name == 'nt':
        executable = str(Path(os.environ.get('SystemRoot', r'C:\Windows'))
                         / 'System32' / 'taskkill.exe')
        try:
            # The Popen handle is retained, and its live PID is the sole tree root.
            subprocess.run(
                [executable, '/PID', str(process.pid), '/T', '/F'],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, shell=False,
                creationflags=subprocess.CREATE_NO_WINDOW, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            if process.poll() is None:
                raise RuntimeError('未能停止本次识别进程，请检查该任务后再重跑。') from error
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('本次识别进程未能及时停止，请检查该任务后再重跑。') from error
        return
    try:
        process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('本次识别进程未能及时停止。') from error


def run_recognition(
    command: list[str], log: Path, cwd: Path, *, env: dict,
    progress: Callable[[float, float | None], None],
    cancel_check: Callable[[], None],
) -> int:
    """Return the native exit code; the caller must validate recognition output.

    A reader thread preserves all native output in the local log. Only a validated
    numeric counter is passed to ``progress``, from this function's calling thread.
    ``cancel_check`` is polled even when the native process is not producing output.
    """
    cancel_check()
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    lock = threading.Lock()
    latest: tuple[float, float] | None = None
    sequence = 0
    errors: list[BaseException] = []
    process: subprocess.Popen | None = None
    reader: threading.Thread | None = None

    with Path(log).open('w', encoding='utf-8', errors='replace', newline='\n') as handle:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            shell=False, creationflags=flags,
        )

        def read_output() -> None:
            nonlocal latest, sequence
            decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
            frame = ''
            overlong = False
            previous_cr = False

            def accept_text(text: str) -> None:
                nonlocal frame, overlong, previous_cr, latest, sequence
                if not text:
                    return
                # Handle CRLF split across reads without inventing an extra line.
                skip_lf = previous_cr
                previous_cr = text.endswith('\r')
                if skip_lf and text.startswith('\n'):
                    text = text[1:]
                normalized = text.replace('\r\n', '\n').replace('\r', '\n')
                handle.write(normalized)
                handle.flush()
                pieces = normalized.split('\n')
                for index, piece in enumerate(pieces):
                    if not overlong:
                        frame += piece
                        if len(frame) > _MAX_FRAME:
                            # Keep the complete log, but bound parser memory.
                            frame = ''
                            overlong = True
                    if index < len(pieces) - 1:
                        if not overlong:
                            value = _progress_frame(frame)
                            if value is not None:
                                with lock:
                                    latest = value
                                    sequence += 1
                        frame = ''
                        overlong = False

            assert process is not None and process.stdout is not None
            try:
                read = getattr(process.stdout, 'read1', process.stdout.read)
                while True:
                    block = read(65536)
                    if not block:
                        break
                    accept_text(decoder.decode(block))
                accept_text(decoder.decode(b'', final=True))
                if frame and not overlong:
                    value = _progress_frame(frame)
                    if value is not None:
                        with lock:
                            latest = value
                            sequence += 1
                handle.flush()
            except BaseException as error:
                with lock:
                    errors.append(error)
            finally:
                try:
                    process.stdout.close()
                except OSError as error:
                    with lock:
                        errors.append(error)

        emitted = 0

        def deliver_progress() -> None:
            nonlocal emitted
            with lock:
                failure = errors[0] if errors else None
                value, revision = latest, sequence
            if failure is not None:
                raise RuntimeError('识别输出读取失败，本次任务已停止；已有结果保留。') from failure
            if value is not None and revision != emitted:
                progress(*value)
                emitted = revision

        try:
            reader = threading.Thread(target=read_output, name='recognition-log', daemon=True)
            reader.start()
            while True:
                cancel_check()
                deliver_progress()
                return_code = process.poll()
                if return_code is not None:
                    break
                time.sleep(_POLL_SECONDS)
            # Drain the final output, while keeping cancellation responsive.
            deadline = time.monotonic() + 5
            while reader.is_alive() and time.monotonic() < deadline:
                cancel_check()
                deliver_progress()
                reader.join(timeout=_POLL_SECONDS)
            if reader.is_alive():
                raise RuntimeError('识别进程已退出，但日志读取未结束；不能确认本次识别结果。')
            deliver_progress()
            handle.flush()
            return return_code
        except BaseException as original_error:
            stop_error = None
            try:
                _stop_owned_process(process)
            except BaseException as error:
                stop_error = error
            finally:
                if reader is not None and reader.ident is not None:
                    reader.join(timeout=3)
                elif process.stdout is not None:
                    process.stdout.close()
            if stop_error is not None:
                raise stop_error from original_error
            raise
