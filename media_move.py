"""Transfer an explicitly selected video across volumes without keeping a duplicate."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable
import uuid


def transfer_video(source: Path, target: Path, expected_hash: str, *,
                   cancel_check: Callable[[], None]) -> None:
    temporary = target.parent / ('.moving-' + uuid.uuid4().hex + '.tmp')
    if temporary.resolve().parent != target.parent.resolve() or target.exists():
        raise ValueError('视频移动目标已存在或临时路径不安全。')
    start = source.stat()
    identity = (start.st_dev, start.st_ino, start.st_size, start.st_mtime_ns)
    digest = hashlib.sha256()
    committed = False

    def source_is_unchanged() -> bool:
        try:
            current = source.stat()
        except OSError:
            return False
        return identity == (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)

    def withdraw_duplicate(target_identity) -> bool:
        # Only remove our copy when the original still exists intact at its initial path.
        if not source_is_unchanged():
            return False
        try:
            current = target.stat()
            if (current.st_dev, current.st_ino) != (target_identity.st_dev, target_identity.st_ino) \
                    or not source_is_unchanged():
                return False
            target.unlink()
            return True
        except FileNotFoundError:
            return source_is_unchanged()
        except OSError:
            return False
    try:
        with source.open('rb') as original, temporary.open('xb') as output:
            while block := original.read(4 * 1024 * 1024):
                cancel_check()
                digest.update(block)
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        cancel_check()
        finish = source.stat()
        if digest.hexdigest() != expected_hash or identity != (
                finish.st_dev, finish.st_ino, finish.st_size, finish.st_mtime_ns):
            raise RuntimeError('移动期间源视频发生变化，已保留原文件，请重新选择。')
        if target.exists():
            raise ValueError('目标出现同名文件，不能覆盖。')
        # Both paths are on the target volume; Windows rename refuses an existing destination.
        target_identity = temporary.stat()
        os.rename(temporary, target)
        committed = True
        if not source_is_unchanged():
            raise RuntimeError(f'源位置已变化；已保留校验完成的视频：{target}。请从此文件继续，原位置未再修改。')
        try:
            source.unlink()
        except OSError as error:
            if withdraw_duplicate(target_identity):
                committed = False
                raise RuntimeError('原视频被占用，已撤回目标文件；原文件仍在，请关闭占用后重试。') from error
            raise RuntimeError(f'无法确认或移除原文件，已保留校验完成的视频：{target}。请检查原位置后从此文件继续。') from error
    finally:
        if not committed and temporary.exists() and temporary.resolve().parent == target.parent.resolve():
            temporary.unlink()
