"""Offline input selection checks; only synthetic files and neutral text."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pipeline


NEUTRAL_SRT = '1\n00:00:01,000 --> 00:00:02,000\nHello, everyone.\n\n'
SYNTHETIC_TS = (b'\x47' + b'\x00' * 187) * 24


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.video_root = self.root / 'videos'
        self.video_root.mkdir()
        self.folder = self.video_root / 'LESSON-001'
        self.folder.mkdir()
        self.settings = dict(pipeline.DEFAULTS, video_root=str(self.video_root))

    def tearDown(self):
        self.temporary.cleanup()

    def make_file(self, name: str, content: bytes = b'synthetic fixture') -> Path:
        path = self.folder / name
        path.write_bytes(content)
        return path

    def test_detects_disguised_media_and_reads_no_more_than_4096_bytes(self):
        examples = (
            ('video.jpeg', SYNTHETIC_TS, {'ts'}),
            ('video.bin', b'\x00\x00\x00\x18ftypisom' + b'\x00' * 40, {'mp4'}),
            ('video.png', b'\x1a\x45\xdf\xa3' + b'\x00' * 40, {'mkv', 'webm'}),
            ('photo.jpg', b'\xff\xd8\xff\xe0' + b'ordinary image header', {None}),
            ('picture.png', b'\x89PNG\r\n\x1a\n' + b'ordinary image header', {None}),
            ('track.m4a', b'known extension does not need decoding', {'m4a'}),
        )
        for name, content, expected in examples:
            with self.subTest(name=name):
                path = self.make_file(name, content)
                self.assertIn(pipeline.detect_media_format(path), expected)

        disguised = self.folder / 'video.jpeg'
        reads = []

        class BoundedReader(io.BytesIO):
            def read(self, size=-1):
                reads.append(size)
                if not 0 <= size <= 4096:
                    raise AssertionError('format detection must use a bounded header read')
                return super().read(size)

        with patch.object(Path, 'open', return_value=BoundedReader(SYNTHETIC_TS)):
            self.assertEqual(pipeline.detect_media_format(disguised), 'ts')
        self.assertTrue(reads)
        self.assertLessEqual(sum(reads), 4096)

    def test_scan_prefers_disguised_media_and_retains_audio_as_a_choice(self):
        video = self.make_file('video.jpeg', SYNTHETIC_TS)
        audio = self.make_file('track.m4a')
        self.make_file('photo.jpg', b'\xff\xd8\xff\xe0image fixture')
        for name in ('video.srt', 'video.zh.srt', 'original.srt', 'zh-CN.srt', 'bilingual.srt'):
            self.make_file(name, NEUTRAL_SRT.encode('utf-8'))
        self.assertEqual(set(pipeline.collect_inputs(self.video_root)), {video, audio})
        report = pipeline.preflight_inputs(self.video_root, self.settings)
        self.assertEqual(len(report['groups']), 1)
        group = report['groups'][0]
        self.assertEqual(group['code'], 'LESSON-001')
        self.assertEqual({item['path'] for item in group['inputs']},
                         {str(video.resolve()), str(audio.resolve())})
        self.assertEqual({item['kind'] for item in group['inputs']}, {'media'})

    def test_scan_excludes_translated_srt_when_no_media_is_present(self):
        original = self.make_file('lesson.srt', NEUTRAL_SRT.encode('utf-8'))
        for name in ('lesson.zh.srt', 'lesson.zh-CN.srt', 'lesson.bilingual.srt',
                     'zh-CN.srt', 'bilingual.srt', 'original.srt'):
            self.make_file(name, NEUTRAL_SRT.encode('utf-8'))
        self.assertEqual(pipeline.collect_inputs(self.video_root), [original])

    def test_single_subtitle_preflight_uses_only_metadata_and_creates_nothing(self):
        source = self.make_file('lesson.srt', NEUTRAL_SRT.encode('utf-8'))
        size = source.stat().st_size
        before = set(self.root.rglob('*'))
        with ExitStack() as stack:
            for name in ('read_text', 'read_bytes', 'open', 'mkdir', 'write_text', 'write_bytes'):
                stack.enter_context(patch.object(Path, name,
                    side_effect=AssertionError(f'preflight must not call Path.{name}')))
            stack.enter_context(patch.object(pipeline, 'fingerprint',
                side_effect=AssertionError('preflight must not hash subtitle contents')))
            stack.enter_context(patch.object(pipeline, 'process',
                side_effect=AssertionError('preflight must not process files')))
            report = pipeline.preflight_inputs(source, self.settings, explicit_code='lesson-002')
        self.assertEqual(report, {'groups': [{'code': 'LESSON-002', 'inputs': [{
            'path': str(source.resolve()), 'name': 'lesson.srt', 'format': 'srt',
            'size_bytes': size, 'kind': 'subtitle',
        }]}]})
        self.assertEqual(set(self.root.rglob('*')), before)

    def test_main_preflight_returns_json_without_key_or_processing(self):
        source = self.make_file('lesson.mp4')
        before = set(self.root.rglob('*'))
        stdout, stderr = io.StringIO(), io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {}, clear=True))
            stack.enter_context(patch.object(sys, 'argv', [
                'pipeline.py', '--input', str(source), '--preflight']))
            stack.enter_context(patch.object(pipeline, 'read_settings', return_value=self.settings))
            for name in ('process', 'download', 'publish', 'fingerprint', 'prepare_job', 'DeepSeekTranslator'):
                stack.enter_context(patch.object(pipeline, name,
                    side_effect=AssertionError(f'preflight must not call {name}')))
            stack.enter_context(patch.object(Path, 'mkdir',
                side_effect=AssertionError('preflight must not create directories')))
            stack.enter_context(redirect_stdout(stdout))
            stack.enter_context(redirect_stderr(stderr))
            result = pipeline.main()
        self.assertEqual(result, 0, stderr.getvalue())
        report = json.loads(stdout.getvalue())
        self.assertEqual(report['groups'][0]['inputs'][0]['path'], str(source.resolve()))
        self.assertEqual(stderr.getvalue(), '')
        self.assertEqual(set(self.root.rglob('*')), before)

    def test_selection_file_processes_only_the_selected_input(self):
        chosen = self.make_file('chosen.mp4', b'first synthetic file')
        ignored = self.make_file('ignored.m4a', b'second synthetic file')
        selection = self.root / 'selection.json'
        selection.write_text(json.dumps([{'path': str(chosen.resolve()), 'code': 'LESSON-001'}]),
                             encoding='utf-8')
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                sys, 'argv', ['pipeline.py', '--selection-file', str(selection)]), patch.object(
                pipeline, 'read_settings', return_value=self.settings), patch.object(
                pipeline, 'process') as process, patch.object(
                pipeline, 'download', side_effect=AssertionError('no download')), patch.object(
                pipeline, 'DeepSeekTranslator', side_effect=AssertionError('no real API')), redirect_stdout(
                stdout), redirect_stderr(stderr):
            result = pipeline.main()
        self.assertEqual(result, 0, stderr.getvalue())
        self.assertEqual(process.call_count, 1)
        self.assertEqual(Path(process.call_args.args[0]).resolve(), chosen.resolve())
        self.assertNotEqual(Path(process.call_args.args[0]).resolve(), ignored.resolve())
        self.assertEqual(process.call_args.args[2].code, 'LESSON-001')


if __name__ == '__main__':
    unittest.main()
