"""Recognition recovery tests using fake engines and neutral temporary SRT files."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pipeline
from subtitle_io import load_srt


NEUTRAL_SRT = '1\n00:00:01,000 --> 00:00:02,000\nHello, everyone.\n\n2\n00:00:03,000 --> 00:00:04,000\nSee you tomorrow.\n\n'
TEARDOWN_CRASH = 3221226505


def completed_log(source: Path, output: Path) -> str:
    return (f"Starting to process: {source.resolve()}\n"
            'Transcription speed: 5.0 audio seconds per second.\n'
            f"Subtitles are written to '{output.resolve()}' directory.\n"
            'Operation finished in: 0:00:01.000\n')


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.media = self.root / 'lesson.wav'
        self.media.write_bytes(b'synthetic audio placeholder; never decoded')
        self.engine = self.root / 'fake-engine.exe'
        self.engine.write_bytes(b'synthetic executable placeholder; never executed')
        self.model = self.root / 'faster-whisper-large-v3-turbo'
        self.model.mkdir()
        (self.model / 'model.bin').write_bytes(b'synthetic model placeholder; never loaded')
        self.work = self.root / 'job' / '.work' / 'synthetic-task'
        self.work.mkdir(parents=True)
        self.target = self.root / 'job' / 'original.srt'
        self.settings = dict(pipeline.DEFAULTS, engine=str(self.engine), model=str(self.model))
        self.attempts = []

    def tearDown(self):
        self.temporary.cleanup()

    def run_fake_engine(self, returncode: int, *, content: str | None = NEUTRAL_SRT,
                        log_variant: str = 'complete'):
        def fake_run(args, *, stdout, stderr, cwd, env, **kwargs):
            source = Path(args[1])
            output = Path(args[args.index('--output_dir') + 1])
            self.attempts.append((source, output))
            if content is not None:
                (output / 'input.srt').write_text(content, encoding='utf-8')
            text = completed_log(source, output)
            if log_variant == 'no_completion':
                text = f"Starting to process: {source.resolve()}\nStill processing audio.\n"
            elif log_variant == 'one_marker':
                text = text.replace('Operation finished in: 0:00:01.000\n', '')
            elif log_variant == 'reverse_order':
                text = (f"Starting to process: {source.resolve()}\n"
                        'Operation finished in: 0:00:01.000\n'
                        f"Subtitles are written to '{output.resolve()}' directory.\n")
            elif log_variant == 'wrong_input':
                text = completed_log(self.root / 'unrelated.wav', output)
            elif log_variant == 'wrong_output':
                text = completed_log(source, self.root / 'unrelated-output')
            stdout.write(text)
            stdout.flush()
            return subprocess.CompletedProcess(args, returncode)
        return fake_run

    def assert_neutral_target(self):
        self.assertEqual([cue.text for cue in load_srt(self.target)],
                         ['Hello, everyone.', 'See you tomorrow.'])

    def assert_isolated_attempt(self):
        self.assertEqual(len(self.attempts), 1)
        _, output = self.attempts[0]
        self.assertNotEqual(output.resolve(), self.work.resolve())
        self.assertTrue(output.resolve().is_relative_to(self.work.resolve()))

    def test_zero_exit_writes_valid_target_in_an_isolated_attempt(self):
        with patch.object(pipeline.subprocess, 'run', side_effect=self.run_fake_engine(0)), redirect_stdout(io.StringIO()):
            pipeline.transcribe(self.media, self.target, self.settings, self.work)
        self.assert_neutral_target()
        self.assert_isolated_attempt()

    def test_nonzero_exit_after_complete_output_recovers_and_records_abnormal_status(self):
        with patch.object(pipeline.subprocess, 'run', side_effect=self.run_fake_engine(TEARDOWN_CRASH)), redirect_stdout(io.StringIO()):
            pipeline.transcribe(self.media, self.target, self.settings, self.work)
        self.assert_neutral_target()
        self.assert_isolated_attempt()
        for path in (self.attempts[0][1] / 'recognition.json', self.work / 'recognition.json'):
            state = json.loads(path.read_text(encoding='utf-8-sig'))
            self.assertEqual(state['status'], 'complete_with_exit_error')
            self.assertEqual(state['engine_exit_code'], TEARDOWN_CRASH)

    def test_partial_or_mismatched_completion_cannot_recover(self):
        variants = ('no_completion', 'one_marker', 'reverse_order', 'wrong_input', 'wrong_output', 'invalid_srt')
        for variant in variants:
            with self.subTest(variant=variant):
                isolated_work = self.work / variant
                isolated_work.mkdir()
                content = 'invalid subtitle fixture' if variant == 'invalid_srt' else NEUTRAL_SRT
                log_variant = 'complete' if variant == 'invalid_srt' else variant
                with patch.object(pipeline.subprocess, 'run', side_effect=self.run_fake_engine(
                        TEARDOWN_CRASH, content=content, log_variant=log_variant)), redirect_stdout(io.StringIO()):
                    with self.assertRaises((RuntimeError, ValueError)):
                        pipeline.transcribe(self.media, self.target, self.settings, isolated_work)
                self.assertFalse(self.target.exists())

    def test_stale_srt_cannot_replace_missing_current_attempt_output(self):
        stale = self.work / 'input.srt'
        stale.write_text(NEUTRAL_SRT, encoding='utf-8')
        old_log = self.work / 'recognition.log'
        old_log.write_text('Previous incomplete attempt.\n', encoding='utf-8')
        old_log_bytes = old_log.read_bytes()
        with patch.object(pipeline.subprocess, 'run', side_effect=self.run_fake_engine(0, content=None)), redirect_stdout(io.StringIO()):
            with self.assertRaises((RuntimeError, ValueError)):
                pipeline.transcribe(self.media, self.target, self.settings, self.work)
        self.assertFalse(self.target.exists())
        self.assertEqual(old_log.read_bytes(), old_log_bytes)
        self.assertTrue(stale.is_file())
        self.assert_isolated_attempt()

    def test_completed_legacy_work_is_reused_without_starting_engine(self):
        source = self.work / 'input.wav'
        source.write_bytes(b'synthetic audio placeholder; never decoded')
        (self.work / 'input.srt').write_text(NEUTRAL_SRT, encoding='utf-8')
        (self.work / 'recognition.log').write_text(completed_log(source, self.work), encoding='utf-8')
        with patch.object(pipeline.subprocess, 'run', side_effect=AssertionError('completed work must not start engine')), redirect_stdout(io.StringIO()):
            pipeline.transcribe(self.media, self.target, self.settings, self.work)
        self.assert_neutral_target()


if __name__ == '__main__':
    unittest.main()
