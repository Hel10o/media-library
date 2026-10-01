"""Offline checks for metadata-only streaming diagnostics and GUI notices."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pipeline


class TranslationStatusTests(unittest.TestCase):
    def test_waiting_records_only_safe_metadata_without_advancing_progress(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, 'emit') as emit:
            record = Path(directory) / 'translation.json'
            report = pipeline.translation_status_reporter(record, 'lesson-001', console=False)
            payload = {'status': 'waiting', 'first_id': 1081, 'last_id': 1110,
                       'completed_cues': 1080, 'total_cues': 4024,
                       'elapsed_seconds': 5, 'received_chars': 123,
                       'requested_model': 'deepseek-flash',
                       'api_key': 'synthetic-secret', 'content': 'private synthetic text',
                       'finish_reason': 'private synthetic text', 'completion_tokens': True}
            report(payload)
            saved = json.loads(record.read_text(encoding='utf-8'))
            self.assertEqual(saved['completed_cues'], 1080)
            self.assertEqual(saved['received_chars'], 123)
            self.assertNotIn('api_key', saved)
            self.assertNotIn('content', saved)
            self.assertNotIn('finish_reason', saved)
            self.assertNotIn('completion_tokens', saved)
            self.assertEqual(json.loads(record.with_suffix('.jsonl').read_text(encoding='utf-8')), saved)
            emit.assert_called_once()
            self.assertEqual(emit.call_args.args[0], 'notice')
            self.assertEqual(emit.call_args.kwargs['stage'], 'translation')
            self.assertNotIn('private', json.dumps(emit.call_args.kwargs))
            # Frequent streaming updates remain available in the latest-state
            # file, but do not flood the journal or move the completion bar.
            report(dict(payload, elapsed_seconds=6, received_chars=999))
            self.assertEqual(emit.call_count, 1)
            self.assertEqual(json.loads(record.read_text(encoding='utf-8'))['completed_cues'], 1080)
            self.assertEqual(len(record.with_suffix('.jsonl').read_text(encoding='utf-8').splitlines()), 1)

    def test_diagnostic_write_failure_does_not_discard_completed_result(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, 'emit'), \
                patch.object(pipeline, 'atomic_json', side_effect=OSError('synthetic failure')), \
                patch('builtins.print') as warning:
            report = pipeline.translation_status_reporter(Path(directory) / 'translation.json',
                                                          'lesson-002', console=False)
            result = {'status': 'completed', 'completed_cues': 30, 'total_cues': 60}
            report(result)
            report(result)
            self.assertEqual(warning.call_count, 1)


if __name__ == '__main__':
    unittest.main()
