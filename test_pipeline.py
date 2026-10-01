"""Offline integration tests; only neutral dialogue and mock API responses."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pipeline
from subtitle_io import DeepSeekTranslator, TransportError, load_srt


SOURCE = '1\n00:00:01,000 --> 00:00:03,500\nこんにちは。\n\n2\n00:00:04,000 --> 00:00:05,000\nまた明日。\n\n'


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base_patch = patch.object(pipeline, 'BASE', self.root)
        self.base_patch.start()
        self.input = self.root / 'input.srt'
        self.input.write_text(SOURCE, encoding='utf-8')
        self.settings = dict(pipeline.DEFAULTS)
        self.settings['video_root'] = str(self.root / 'videos')
        self.args = argparse.Namespace(transcribe_only=False, publish=False, code='VIDEO-001')

    def tearDown(self):
        self.base_patch.stop()
        self.temp.cleanup()

    def response(self, request):
        data = json.loads(request['messages'][1]['content'])
        result = {'items': [{'id': item['id'], 'text': {1: '你好。', 2: '明天见。'}[item['id']]}
                            for item in data['items']]}
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(result, ensure_ascii=False)}}]}

    def test_complete_local_srt_and_resume_without_api(self):
        calls = []

        def transport(body):
            calls.append(body)
            return self.response(body)

        def factory(**kwargs):
            return DeepSeekTranslator(**kwargs, transport=transport)

        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                pipeline, 'DeepSeekTranslator', side_effect=factory):
            job = pipeline.process(self.input, self.settings, self.args)
            self.assertEqual(len(calls), 1)
            with patch.object(pipeline, 'DeepSeekTranslator', side_effect=AssertionError('must reuse outputs')):
                self.assertEqual(pipeline.process(self.input, self.settings, self.args), job)
        self.assertEqual(self.input.read_text(encoding='utf-8'), SOURCE)
        self.assertEqual(pipeline.validate_outputs(job / 'original.srt', job / 'zh-CN.srt', job / 'bilingual.srt'), 2)
        self.assertEqual(load_srt(job / 'zh-CN.srt')[0].text, '你好。')
        self.assertEqual(load_srt(job / 'bilingual.srt')[0].text, 'こんにちは。\n你好。')
        manifest = json.loads((job / 'manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(manifest['timing_validated'])
        self.assertNotIn('api_key', manifest)

    def test_partial_output_recovers_from_cache(self):
        def factory(**kwargs):
            return DeepSeekTranslator(**kwargs, transport=self.response)

        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                pipeline, 'DeepSeekTranslator', side_effect=factory):
            job = pipeline.process(self.input, self.settings, self.args)
            (job / 'bilingual.srt').unlink()
        def cached_factory(**kwargs):
            return DeepSeekTranslator(**kwargs, transport=lambda _: self.fail('unexpected API call'))
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                pipeline, 'DeepSeekTranslator', side_effect=cached_factory):
            pipeline.process(self.input, self.settings, self.args)
        self.assertTrue((job / 'bilingual.srt').is_file())

    def test_translation_failure_does_not_upload(self):
        self.settings['publish'] = True
        with patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline-test-only'}), patch.object(
                pipeline, 'DeepSeekTranslator') as constructor, patch.object(pipeline, 'publish') as publish:
            constructor.return_value.translate.side_effect = TransportError('HTTP 402', status=402)
            with self.assertRaises(TransportError):
                pipeline.process(self.input, self.settings, self.args)
            publish.assert_not_called()
        self.assertEqual(len(list((self.root / 'videos').rglob('original.srt'))), 1)
        self.assertFalse(list((self.root / 'videos').rglob('zh-CN.srt')))

    def test_changed_content_has_new_job(self):
        before = pipeline.fingerprint(self.input, self.settings)
        self.input.write_text(SOURCE.replace('こんにちは。', 'こんばんは。'), encoding='utf-8')
        self.assertNotEqual(before, pipeline.fingerprint(self.input, self.settings))

    def test_public_repository_is_rejected_before_staging(self):
        (self.root / '.git').mkdir()
        self.settings['github_repo'] = 'example/subtitles'
        with patch.object(pipeline, 'run', return_value='false') as run:
            with self.assertRaisesRegex(RuntimeError, '私有'):
                pipeline.publish(self.root / 'subtitles' / 'job', self.settings)
        self.assertEqual(run.call_count, 1)

    def test_unrelated_staged_file_stops_upload(self):
        (self.root / '.git').mkdir()
        self.settings['github_repo'] = 'example/subtitles'
        with patch.object(pipeline, 'run', side_effect=[
                'true', 'https://github.com/example/subtitles.git', '.env']) as run:
            with self.assertRaisesRegex(RuntimeError, '暂存区'):
                pipeline.publish(self.root / 'subtitles' / 'job', self.settings)
        self.assertEqual(run.call_count, 3)

    def test_remote_mismatch_stops_upload(self):
        (self.root / '.git').mkdir()
        self.settings['github_repo'] = 'example/subtitles'
        with patch.object(pipeline, 'run', side_effect=['true', 'https://github.com/other/public.git']) as run:
            with self.assertRaisesRegex(RuntimeError, '不一致'):
                pipeline.publish(self.root / 'subtitles' / 'job', self.settings)
        self.assertEqual(run.call_count, 2)


if __name__ == '__main__':
    unittest.main()
