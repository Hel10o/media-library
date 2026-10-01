"""Offline checks for the isolated, allowlisted GitHub subtitle publisher."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import github_archive


class ArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.job = self.root / 'abc-123'
        self.job.mkdir()
        self.tool = self.root / 'tool'
        self.tool.mkdir()
        (self.job / 'original.srt').write_text(
            '1\n00:00:01,000 --> 00:00:02,000\nHello.\n', encoding='utf-8')
        (self.job / 'zh-CN.srt').write_text(
            '1\n00:00:01,000 --> 00:00:02,000\n你好。\n', encoding='utf-8')
        (self.job / 'video.mp4').write_bytes(b'only-one-video')
        (self.job / 'private.txt').write_text('not-an-upload', encoding='utf-8')
        self.commands: list[list[str]] = []
        self.expected = ['subtitles/abc-123/original.srt',
                         'subtitles/abc-123/zh-CN.srt']
        self.changed = '\0'.join(self.expected) + '\0'
        self.stage_entries = '\0'.join(
            '100644 1234 0\t' + name for name in self.expected) + '\0'
        self.checkout: Path | None = None
        self.checkout_hook = lambda _checkout: None
        self.push_codes = [0]
        self.push_snapshots: list[dict[str, bytes]] = []

    def checked(self, command, _action, *, cwd=None, env=None):
        self.commands.append(command)
        if command[:3] == ['gh', 'api', 'user']:
            return '{"login":"tester","id":123}'
        if 'check-ref-format' in command:
            return ''
        if 'ls-remote' in command:
            return '1234\trefs/heads/main'
        if 'clone' in command:
            self.checkout = Path(command[-1])
            self.checkout.mkdir()
            (self.checkout / 'README.md').write_bytes(b'existing project')
            self.checkout_hook(self.checkout)
            return ''
        if 'ls-files' in command:
            return self.stage_entries
        if 'diff' in command:
            return self.changed
        return ''

    def invoke(self, command, *, cwd, env):
        self.commands.append(command)
        self.assertIn('push', command)
        # Capture the clone before the publisher removes its temporary workspace.
        self.push_snapshots.append({
            path.relative_to(cwd).as_posix(): path.read_bytes()
            for path in Path(cwd).rglob('*') if path.is_file()
        })
        code = self.push_codes.pop(0)
        return subprocess.CompletedProcess(command, code, '',
                                           'non-fast-forward' if code else '')

    def publish(self):
        with mock.patch.object(github_archive.shutil, 'which', return_value='available'), \
                mock.patch.object(github_archive, '_metadata',
                                  return_value={'private': True, 'push': True, 'branch': 'main'}), \
                mock.patch.object(github_archive, '_checked', side_effect=self.checked), \
                mock.patch.object(github_archive, '_invoke', side_effect=self.invoke), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            result = github_archive.publish_subtitles(self.job, 'tester/library', self.tool)
        return result, output.getvalue()

    def test_prefix_url_and_only_two_subtitles_are_staged(self):
        result, output = self.publish()
        self.assertEqual(result, 'https://github.com/tester/library/tree/main/subtitles/abc-123')
        self.assertIn('tester/library/subtitles/abc-123', output)
        add = next(command for command in self.commands if 'add' in command)
        self.assertEqual(add[add.index('--') + 1:], self.expected)
        self.assertEqual(set(self.push_snapshots[0]), {'README.md', *self.expected})
        self.assertEqual(self.push_snapshots[0]['README.md'], b'existing project')
        self.assertEqual((self.job / 'video.mp4').read_bytes(), b'only-one-video')
        self.assertFalse((self.checkout / 'abc-123').exists())
        self.assertFalse(self.checkout.exists())

    def test_identical_subtitles_return_prefixed_url_without_push(self):
        self.changed = ''
        result, output = self.publish()
        self.assertTrue(result.endswith('/subtitles/abc-123'))
        self.assertIn('tester/library/subtitles/abc-123', output)
        self.assertFalse(self.push_snapshots)
        self.assertFalse(any('commit' in command for command in self.commands))

    def test_unrelated_staged_file_stops_before_commit_or_push(self):
        self.changed += 'deepseek_api_key.txt\0'
        with self.assertRaisesRegex(RuntimeError, '允许上传范围之外'):
            self.publish()
        self.assertFalse(self.push_snapshots)
        self.assertFalse(any('commit' in command for command in self.commands))

    def test_symlink_subtitles_parent_stops_before_staging(self):
        original = Path.is_symlink
        with mock.patch.object(Path, 'is_symlink',
                               lambda path: path.name == 'subtitles' or original(path)):
            with self.assertRaisesRegex(ValueError, '符号链接'):
                self.publish()
        self.assertFalse(any('add' in command for command in self.commands))
        self.assertFalse(self.push_snapshots)

    def test_symlink_code_directory_stops_before_staging(self):
        original = Path.is_symlink
        with mock.patch.object(Path, 'is_symlink',
                               lambda path: (path.name == 'abc-123'
                                             and path.parent.name == 'subtitles') or original(path)):
            with self.assertRaisesRegex(ValueError, '符号链接'):
                self.publish()
        self.assertFalse(any('add' in command for command in self.commands))

    def test_parent_existing_as_file_stops_before_staging(self):
        self.checkout_hook = lambda checkout: (checkout / 'subtitles').write_bytes(b'file')
        with self.assertRaisesRegex(ValueError, '不是普通文件夹'):
            self.publish()
        self.assertFalse(any('add' in command for command in self.commands))

    def test_real_external_symlink_parent_stops_without_writing_target(self):
        external = self.root / 'external'
        external.mkdir()
        probe = self.root / 'symlink-probe'
        try:
            probe.symlink_to(external, target_is_directory=True)
        except OSError:
            self.skipTest('This Windows account cannot create symbolic links.')
        probe.unlink()
        self.checkout_hook = lambda checkout: (checkout / 'subtitles').symlink_to(
            external, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, '符号链接'):
            self.publish()
        self.assertEqual(list(external.iterdir()), [])
        self.assertFalse(any('add' in command for command in self.commands))

    def test_symlink_staged_file_type_stops_before_commit(self):
        self.stage_entries = self.stage_entries.replace('100644 ', '120000 ', 1)
        with self.assertRaisesRegex(RuntimeError, '符号链接或异常文件类型'):
            self.publish()
        self.assertFalse(self.push_snapshots)
        self.assertFalse(any('commit' in command for command in self.commands))

    def test_wrong_stage_path_stops_before_commit(self):
        self.stage_entries = self.stage_entries.replace(self.expected[0], 'README.md')
        with self.assertRaisesRegex(RuntimeError, '符号链接或异常文件类型'):
            self.publish()
        self.assertFalse(self.push_snapshots)

    def test_concurrent_push_retry_keeps_prefixed_allowlist(self):
        self.push_codes = [1, 0]
        result, _output = self.publish()
        self.assertTrue(result.endswith('/subtitles/abc-123'))
        self.assertEqual(len(self.push_snapshots), 2)
        for snapshot in self.push_snapshots:
            self.assertEqual(set(snapshot), {'README.md', *self.expected})
        adds = [command for command in self.commands if 'add' in command]
        self.assertEqual(len(adds), 2)
        for command in adds:
            self.assertEqual(command[command.index('--') + 1:], self.expected)


if __name__ == '__main__':
    unittest.main()
