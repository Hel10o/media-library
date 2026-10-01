"""Offline checks for per-video folders; all media and services are synthetic."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pipeline
from subtitle_io import DeepSeekTranslator, load_srt


SOURCE = '1\n00:00:01,000 --> 00:00:03,500\nこんにちは。\n\n2\n00:00:04,000 --> 00:00:05,000\nまた明日。\n\n'
FINAL_FILES = {'original.srt', 'zh-CN.srt', 'bilingual.srt', 'manifest.json'}


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.tool = self.root / 'tool'
        self.tool.mkdir()
        self.video_root = self.root / 'videos'
        self.video_root.mkdir()
        self.incoming = self.root / 'incoming'
        self.incoming.mkdir()
        self.source = self.incoming / 'lesson-001.srt'
        self.source.write_text(SOURCE, encoding='utf-8')
        self.settings = dict(pipeline.DEFAULTS, video_root=str(self.video_root))
        self.args = argparse.Namespace(transcribe_only=False, publish=False, code='lesson-001')
        self.base_patch = patch.object(pipeline, 'BASE', self.tool)
        self.base_patch.start()

    def tearDown(self):
        self.base_patch.stop()
        self.temporary.cleanup()

    def test_code_is_normalized_and_cannot_escape_or_use_reserved_names(self):
        self.assertEqual(pipeline.normalize_code('lesson-001'), 'LESSON-001')
        for invalid in ('', '.', '..', '../lesson', 'lesson/other', r'lesson\other',
                        'C:lesson', 'CON', 'con.txt', 'NUL', 'COM1', 'LPT9', 'a\x00b'):
            with self.subTest(code=invalid), self.assertRaises((ValueError, RuntimeError)):
                pipeline.normalize_code(invalid)

    def test_code_inference_respects_explicit_id_parent_and_loose_filename(self):
        nested = self.video_root / 'lesson-002' / 'video.mp4'
        loose = self.video_root / 'lesson-003.mp4'
        self.assertEqual(pipeline.infer_code(nested, self.video_root), 'LESSON-002')
        self.assertEqual(pipeline.infer_code(loose, self.video_root), 'LESSON-003')
        self.assertEqual(pipeline.infer_code(nested, self.video_root, explicit='lesson-004'), 'LESSON-004')

    def test_prepare_job_keeps_input_and_reuses_same_content(self):
        job, local_input, job_id = pipeline.prepare_job(self.source, self.settings, 'LESSON-001')
        self.assertEqual(job, self.video_root / 'LESSON-001')
        self.assertTrue(local_input.is_relative_to(job))
        self.assertEqual(local_input.read_text(encoding='utf-8'), SOURCE)
        self.assertEqual(self.source.read_text(encoding='utf-8'), SOURCE)
        self.assertTrue((job / '.work' / 'task.json').is_file())
        again = pipeline.prepare_job(self.source, self.settings, 'LESSON-001')
        self.assertEqual(again, (job, local_input, job_id))
        self.assertEqual(pipeline.prepare_job(local_input, self.settings, 'LESSON-001'), again)

    def test_changed_content_cannot_overwrite_same_code(self):
        job, local_input, _ = pipeline.prepare_job(self.source, self.settings, 'LESSON-001')
        previous_state = (job / '.work' / 'task.json').read_bytes()
        other = self.incoming / 'other.srt'
        other.write_text(SOURCE.replace('こんにちは。', 'こんばんは。'), encoding='utf-8')
        with self.assertRaises((ValueError, RuntimeError)):
            pipeline.prepare_job(other, self.settings, 'LESSON-001')
        self.assertEqual(local_input.read_text(encoding='utf-8'), SOURCE)
        self.assertEqual((job / '.work' / 'task.json').read_bytes(), previous_state)

    def test_cross_volume_link_failure_falls_back_to_copy(self):
        with patch.object(pipeline.os, 'link', side_effect=OSError('different volume')):
            job, local_input, _ = pipeline.prepare_job(self.source, self.settings, 'LESSON-001')
        self.assertEqual(local_input.read_bytes(), self.source.read_bytes())
        self.assertFalse(os.path.samefile(local_input, self.source))
        self.assertTrue((job / '.work' / 'task.json').is_file())

    def test_changed_configuration_cannot_reuse_outputs_under_same_code(self):
        job, _, _ = pipeline.prepare_job(self.source, self.settings, 'LESSON-001')
        previous_state = (job / '.work' / 'task.json').read_bytes()
        changed = dict(self.settings, source_language='English', language='en')
        with self.assertRaises((ValueError, RuntimeError)):
            pipeline.prepare_job(self.source, changed, 'LESSON-001')
        self.assertEqual((job / '.work' / 'task.json').read_bytes(), previous_state)

    def test_scan_prefers_media_and_skips_generated_hidden_and_deeper_inputs(self):
        loose = self.video_root / 'lesson-010.mp4'
        loose.write_bytes(b'synthetic placeholder, never decoded')
        (self.video_root / 'lesson-010.srt').write_text(SOURCE, encoding='utf-8')
        nested = self.video_root / 'lesson-011'
        nested.mkdir()
        clip = nested / 'video.mp4'
        clip.write_bytes(b'another synthetic placeholder')
        for name in ('original.srt', 'zh-CN.srt', 'bilingual.srt', 'video.srt'):
            (nested / name).write_text(SOURCE, encoding='utf-8')
        subtitle_folder = self.video_root / 'lesson-012'
        subtitle_folder.mkdir()
        supplied_srt = subtitle_folder / 'supplied.srt'
        supplied_srt.write_text(SOURCE, encoding='utf-8')
        for folder in (self.video_root / '.cache', nested / '.work', nested / 'deeper'):
            folder.mkdir()
            (folder / 'ignored.mp4').write_bytes(b'ignored synthetic data')
        self.assertEqual(set(pipeline.collect_inputs(self.video_root)), {loose, clip, supplied_srt})

    def test_complete_srt_process_keeps_results_and_cache_in_video_folder(self):
        requests = []

        def transport(request):
            requests.append(request)
            items = json.loads(request['messages'][1]['content'])['items']
            result = {'items': [{'id': item['id'], 'text': {1: '你好。', 2: '明天见。'}[item['id']]}
                                for item in items]}
            return {'choices': [{'finish_reason': 'stop', 'message': {
                'content': json.dumps(result, ensure_ascii=False)}}]}

        def factory(**kwargs):
            self.assertEqual(Path(kwargs['cache_dir']), self.video_root / 'LESSON-001' / '.cache' / 'translation')
            return DeepSeekTranslator(**kwargs, transport=transport)

        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                pipeline, 'DeepSeekTranslator', side_effect=factory):
            job = pipeline.process(self.source, self.settings, self.args)
            self.assertEqual(job, self.video_root / 'LESSON-001')
            self.assertEqual(len(requests), 1)
            with patch.object(pipeline, 'DeepSeekTranslator', side_effect=AssertionError('must reuse outputs')):
                self.assertEqual(pipeline.process(self.source, self.settings, self.args), job)
        self.assertTrue(FINAL_FILES.issubset({p.name for p in job.iterdir()}))
        self.assertTrue(list((job / '.cache' / 'translation').glob('*.json')))
        self.assertEqual(load_srt(job / 'zh-CN.srt')[0].text, '你好。')
        self.assertEqual(pipeline.validate_outputs(job / 'original.srt', job / 'zh-CN.srt', job / 'bilingual.srt'), 2)
        self.assertFalse((self.tool / '.work').exists())
        self.assertFalse((self.tool / 'subtitles').exists())

    def test_publish_checks_first_and_mirrors_only_final_allowlist(self):
        (self.tool / '.git').mkdir()
        self.settings['github_repo'] = 'example/private-subtitles'
        job = self.video_root / 'LESSON-001'
        job.mkdir()
        for name in FINAL_FILES - {'manifest.json'}:
            (job / name).write_text(SOURCE, encoding='utf-8')
        (job / 'manifest.json').write_text('{"timing_validated": true}\n', encoding='utf-8')
        (job / 'video.mp4').write_bytes(b'local media only')
        (job / 'recognition.log').write_text('local log only', encoding='utf-8')
        (job / '.cache').mkdir()
        (job / '.cache' / 'local-cache.json').write_text('{}', encoding='utf-8')
        mirror = self.tool / 'subtitles' / 'LESSON-001'
        commands = []

        def run(command, *, cwd=None):
            commands.append(command)
            if command[:2] == ['gh', 'api']:
                self.assertFalse(mirror.exists())
                return 'true'
            if command[:4] == ['git', 'remote', 'get-url', 'origin']:
                self.assertFalse(mirror.exists())
                return 'https://github.com/example/private-subtitles.git'
            if command[:4] == ['git', 'diff', '--cached', '--name-only']:
                if '--' not in command:
                    self.assertFalse(mirror.exists())
                    return ''
                return 'subtitles/LESSON-001/zh-CN.srt'
            return ''

        with patch.object(pipeline, 'run', side_effect=run):
            pipeline.publish(job, self.settings)
        self.assertEqual({p.name for p in mirror.iterdir()}, FINAL_FILES)
        for name in FINAL_FILES:
            self.assertEqual((mirror / name).read_bytes(), (job / name).read_bytes())
        additions = [command for command in commands if command[:2] == ['git', 'add']]
        self.assertEqual(len(additions), 1)
        paths = additions[0][additions[0].index('--') + 1:]
        self.assertEqual({Path(value).name for value in paths}, FINAL_FILES)
        for command in commands:
            self.assertFalse(any(str(self.video_root) in value for value in command))

    def test_explicit_reserved_srt_names_are_not_mistaken_for_existing_translations(self):
        def transport(request):
            items = json.loads(request['messages'][1]['content'])['items']
            result = {'items': [{'id': item['id'], 'text': {1: '你好。', 2: '明天见。'}[item['id']]}
                                for item in items]}
            return {'choices': [{'finish_reason': 'stop', 'message': {
                'content': json.dumps(result, ensure_ascii=False)}}]}

        def factory(**kwargs):
            return DeepSeekTranslator(**kwargs, transport=transport)

        for number, name in enumerate(('original.srt', 'zh-CN.srt', 'bilingual.srt'), 20):
            with self.subTest(input_name=name):
                supplied = self.incoming / name
                supplied.write_text(SOURCE, encoding='utf-8')
                args = argparse.Namespace(transcribe_only=False, publish=False, code=f'lesson-{number}')
                with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                        pipeline, 'DeepSeekTranslator', side_effect=factory):
                    job = pipeline.process(supplied, self.settings, args)
                self.assertEqual(supplied.read_text(encoding='utf-8'), SOURCE)
                self.assertEqual(load_srt(job / 'original.srt')[0].text, 'こんにちは。')
                self.assertEqual(load_srt(job / 'zh-CN.srt')[0].text, '你好。')
                self.assertEqual(load_srt(job / 'bilingual.srt')[0].text, 'こんにちは。\n你好。')


if __name__ == '__main__':
    unittest.main()
