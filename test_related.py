"""Related-file archiving checks using only temporary synthetic input files."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pipeline


NEUTRAL_SRT = '1\n00:00:01,000 --> 00:00:02,000\nHello, everyone.\n\n'
TRANSLATED_SRT = '1\n00:00:01,000 --> 00:00:02,000\n大家好。\n\n'


class RelatedFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.video_root = self.root / 'videos'
        self.video_root.mkdir()
        self.settings = dict(pipeline.DEFAULTS, video_root=str(self.video_root))

    def tearDown(self):
        self.temporary.cleanup()

    def test_loose_media_and_related_subtitles_are_archived_and_cached_job_adds_new_sidecar(self):
        media = self.video_root / 'lesson-030.mp4'
        media.write_bytes(b'synthetic media placeholder; never decoded')
        original = self.video_root / 'lesson-030.srt'
        original.write_text(NEUTRAL_SRT, encoding='utf-8')
        translated = self.video_root / 'lesson-030.zh.srt'
        translated.write_text(TRANSLATED_SRT, encoding='utf-8')
        unrelated = self.video_root / 'other.srt'
        unrelated.write_text(NEUTRAL_SRT, encoding='utf-8')

        job, local_input, job_id = pipeline.prepare_job(media, self.settings, 'LESSON-030')
        self.assertEqual(job, self.video_root / 'LESSON-030')
        self.assertEqual(local_input, job / media.name)
        for source in (media, original, translated):
            self.assertEqual((job / source.name).read_bytes(), source.read_bytes())
            self.assertTrue(source.is_file(), 'archiving must retain the original input')
        self.assertFalse((job / unrelated.name).exists())

        # The fast cache-return path must also preserve newly added related files.
        added = self.video_root / 'lesson-030.en.srt'
        added.write_text(NEUTRAL_SRT, encoding='utf-8')
        self.assertEqual(pipeline.prepare_job(media, self.settings, 'LESSON-030'),
                         (job, local_input, job_id))
        self.assertEqual((job / added.name).read_bytes(), added.read_bytes())
        self.assertFalse((job / unrelated.name).exists())

    def test_conflicting_related_subtitle_is_not_overwritten(self):
        media = self.video_root / 'lesson-031.mp4'
        media.write_bytes(b'synthetic media placeholder; never decoded')
        source = self.video_root / 'lesson-031.srt'
        source.write_text(NEUTRAL_SRT, encoding='utf-8')
        job = self.video_root / 'LESSON-031'
        job.mkdir()
        existing = job / source.name
        existing.write_text(TRANSLATED_SRT, encoding='utf-8')
        before = existing.read_bytes()

        with self.assertRaises((ValueError, RuntimeError)):
            pipeline.prepare_job(media, self.settings, 'LESSON-031')
        self.assertEqual(existing.read_bytes(), before)
        self.assertEqual(source.read_text(encoding='utf-8'), NEUTRAL_SRT)


if __name__ == '__main__':
    unittest.main()
