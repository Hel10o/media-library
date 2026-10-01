"""Cancellation regression: temporary neutral SRT, no engine or service calls."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pipeline


SOURCE = '1\n00:00:01,000 --> 00:00:02,000\nHello.\n\n'


class InterruptTests(unittest.TestCase):
    def test_interrupted_directory_or_explicit_srt_returns_130_without_traceback_or_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'lesson-001.srt'
            source.write_text(SOURCE, encoding='utf-8')
            settings = dict(pipeline.DEFAULTS, video_root=str(root), publish=True)
            for input_path in (root, source):
                with self.subTest(input_path_type='directory' if input_path == root else 'srt'):
                    stdout, stderr = io.StringIO(), io.StringIO()
                    argv = ['pipeline.py', '--input', str(input_path), '--code', 'LESSON-001', '--publish']
                    with patch.object(pipeline.sys, 'argv', argv), patch.object(
                            pipeline, 'read_settings', return_value=settings), patch.object(
                            pipeline, 'collect_inputs', return_value=[source]) as scan, patch.object(
                            pipeline, 'process', side_effect=KeyboardInterrupt) as process, patch.object(
                            pipeline, 'publish', side_effect=AssertionError('must not publish')) as publish, patch.object(
                            pipeline.subprocess, 'run', side_effect=AssertionError('must not launch an engine')) as run, patch.dict(
                            os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), redirect_stdout(stdout), redirect_stderr(stderr):
                        result = pipeline.main()
                    self.assertEqual(result, 130)
                    scan.assert_called_once_with(input_path.resolve())
                    process.assert_called_once()
                    self.assertEqual(process.call_args.args[0], source)
                    publish.assert_not_called()
                    run.assert_not_called()
                    self.assertIn('任务已取消', stderr.getvalue())
                    self.assertNotIn('Traceback', stdout.getvalue() + stderr.getvalue())
                    self.assertNotIn('offline-test-only', stdout.getvalue() + stderr.getvalue())
                    self.assertEqual(source.read_text(encoding='utf-8'), SOURCE)
                    self.assertFalse((root / 'LESSON-001').exists())


if __name__ == '__main__':
    unittest.main()
