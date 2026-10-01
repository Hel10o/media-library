"""Offline tests: no real API calls, credentials, or downloads."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from api_transport import StreamingAPIError
from subtitle_io import (Cue, DeepSeekTranslator, SubtitleError, TranslationError,
                         TranslationResponseError, TransportError, batch_cues,
                         load_srt, parse_srt, render_srt, write_srt, _repetition_parts)


def completion(items, finish_reason="stop"):
    return {"choices": [{"finish_reason": finish_reason, "message": {
        "content": json.dumps({"items": items}, ensure_ascii=False)}}]}


class SubtitleIOTests(unittest.TestCase):
    def setUp(self):
        self.cues = [Cue(2, 100, 1100, 'こんにちは「友達」😀\\"'),
                     Cue(9, 2250, 4500, "<i>明日\n会いましょう</i>")]
        self.translations = {2: '你好“朋友”😀\\"', 9: "<i>明天\n见面吧</i>"}

    def test_roundtrip_unicode_ids_and_timeline(self):
        document = "\ufeff" + render_srt(self.cues).replace("\n", "\r\n")
        self.assertEqual(parse_srt(document), self.cues)
        chinese = parse_srt(render_srt(self.cues, self.translations))
        bilingual = parse_srt(render_srt(self.cues, self.translations, bilingual=True))
        for original, translated, dual in zip(self.cues, chinese, bilingual):
            self.assertEqual((original.index, original.start_ms, original.end_ms),
                             (translated.index, translated.start_ms, translated.end_ms))
            self.assertEqual((original.index, original.start_ms, original.end_ms),
                             (dual.index, dual.start_ms, dual.end_ms))
            self.assertEqual(dual.text, original.text + "\n" + self.translations[original.index])

    def test_invalid_srt_is_rejected(self):
        documents = ["", "1\n00:61:00,000 --> 00:62:00,000\nText\n",
                     "1\n00:00:01,000 --> 00:00:00,000\nText\n",
                     "1\n00:00:01.000 --> 00:00:02.000\nText\n",
                     "1\n00:00:01,000 --> 00:00:02,000\n\n",
                     "1\n00:00:01,000 --> 00:00:02,000\nOne\n\n"
                     "1\n00:00:03,000 --> 00:00:04,000\nTwo\n"]
        for document in documents:
            with self.subTest(document=document), self.assertRaises(SubtitleError):
                parse_srt(document)

    def test_batch_limits(self):
        cues = [Cue(i, i * 1000, i * 1000 + 900, "字" * 4) for i in range(1, 8)]
        batches = batch_cues(cues, max_chars=12, max_cues=2)
        self.assertEqual([len(batch) for batch in batches], [2, 2, 2, 1])
        self.assertTrue(all(sum(len(cue.text) for cue in batch) <= 12 for batch in batches))
        with self.assertRaises(SubtitleError):
            batch_cues(cues, max_chars=3)

    def test_write_refuses_input_and_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.srt"
            original = render_srt(self.cues)
            source.write_text(original, encoding="utf-8")
            with self.assertRaises(SubtitleError):
                write_srt(source, self.cues, self.translations, source_path=source, overwrite=True)
            self.assertEqual(source.read_text(encoding="utf-8"), original)
            alias = Path(directory) / "source-alias.srt"
            os.link(source, alias)
            with self.assertRaises(SubtitleError):
                write_srt(alias, self.cues, self.translations, source_path=source, overwrite=True)
            output = Path(directory) / "translated.srt"
            write_srt(output, self.cues, self.translations, source_path=source)
            self.assertEqual([cue.text for cue in load_srt(output)], list(self.translations.values()))
            with self.assertRaises(FileExistsError):
                write_srt(output, self.cues, self.translations)

    def test_atomic_output_crash_leaves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "translated.srt"
            output.write_text("previous complete file", encoding="utf-8")
            with patch("subtitle_io.os.replace", side_effect=OSError("simulated commit failure")):
                with self.assertRaises(OSError):
                    write_srt(output, self.cues, self.translations, overwrite=True)
            self.assertEqual(output.read_text(encoding="utf-8"), "previous complete file")
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


class RepetitionPartTests(unittest.TestCase):
    def test_periodic_parts_reproduce_every_source_character(self):
        cases = [
            ("あい" * 111 + "う", [("あい", 111), ("う", 1)]),
            ("Prefix" + "あ" * 222, [("Prefix", 1), ("あ", 222)]),
            ("Prefix" + "あい" * 111 + "う", [("Prefix", 1), ("あい", 111), ("う", 1)]),
            ("abcdefgh" * 16, [("abcdefgh", 16)]),
            ("ab" * 32, [("ab", 32)]),
        ]
        for source, expected in cases:
            with self.subTest(source_chars=len(source), expected_parts=len(expected)):
                parts = _repetition_parts(source)
                self.assertEqual(parts, expected)
                self.assertEqual("".join(part * count for part, count in parts), source)

    def test_short_formatted_and_low_coverage_sources_are_not_factored(self):
        sources = ["こんにちは、今日は晴れです。", "a" * 63, "abcdefgh" * 15,
                   "abcdefghi" * 16, "P" * 40 + "ab" * 32 + "S" * 40,
                   "<i>" + "ab" * 111 + "</i>", r"{\an8}" + "ab" * 111,
                   "ab" * 111 + "\n", "ab" * 111 + "\r"]
        for number, source in enumerate(sources):
            with self.subTest(case=number):
                self.assertIsNone(_repetition_parts(source))

    def test_whitespace_only_parts_are_not_sent_as_private_cues(self):
        sources = [" " + "あ" * 80 + " ", " " * 80, "Prefix" + " " * 222]
        for number, source in enumerate(sources):
            with self.subTest(case=number):
                self.assertIsNone(_repetition_parts(source))


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cues = [Cue(1, 0, 1000, 'こんにちは "友達" 😀\\\nはい'),
                     Cue(3, 1100, 2400, "<b>また明日</b>")]
        self.items = [{"id": 1, "text": '你好 "朋友" 😀\\\n好的'},
                      {"id": 3, "text": "<b>明天见</b>"}]

    def translator(self, transport, **kwargs):
        return DeepSeekTranslator("offline-test-key", cache_dir=self.directory.name,
                                  transport=transport, sleep=lambda _: None, **kwargs)

    def test_request_shape_and_unicode_escaping(self):
        requests = []
        def transport(request):
            requests.append(request)
            # Exercise UTF-8 encode/decode and JSON escaping like the real transport.
            request = json.loads(json.dumps(request, ensure_ascii=False).encode("utf-8"))
            self.assertEqual(json.loads(request["messages"][1]["content"])["items"][0]["text"],
                             self.cues[0].text)
            self.assertEqual(request["thinking"], {"type": "disabled"})
            self.assertNotIn("response_format", request)
            self.assertEqual(request["max_tokens"], 32768)
            self.assertTrue(request["stream"])
            self.assertEqual(request["stream_options"], {"include_usage": True})
            return completion(self.items)
        result = self.translator(transport).translate(self.cues)
        self.assertEqual(result, {item["id"]: item["text"] for item in self.items})
        self.assertEqual(len(requests), 1)
        self.assertNotIn("offline-test-key", json.dumps(requests))

    def test_missing_duplicate_extra_or_nonempty_ids_rejected(self):
        invalid = [self.items[:1], self.items + [self.items[0]],
                   self.items + [{"id": 5, "text": "多余"}],
                   [{"id": 1, "text": " "}, self.items[1]],
                   [{"id": True, "text": "你好"}, self.items[1]],
                   [{"id": "1", "text": "你好"}, self.items[1]],
                   [{"id": 1, "text": "你好"}, {"id": 3, "text": "标签缺失"}]]
        for number, items in enumerate(invalid):
            cache = Path(self.directory.name) / str(number)
            with self.subTest(case=number):
                translator = DeepSeekTranslator("offline-test-key", cache_dir=cache,
                                                transport=lambda request: completion(items),
                                                sleep=lambda _: None)
                with self.assertRaises(TranslationError):
                    translator.translate(self.cues)
                # A good child can be saved before a later child fails.  Every
                # saved translation must still pass ID/text/tag validation.
                source_by_id = {cue.index: cue for cue in self.cues}
                for path in cache.glob("*.json"):
                    if path.name.endswith(".split.json"):
                        continue
                    envelope = json.loads(path.read_text(encoding="utf-8"))
                    saved = envelope["result"]["items"]
                    saved_cues = [source_by_id[item["id"]] for item in saved]
                    translated = {item["id"]: item["text"] for item in saved}
                    render_srt(saved_cues, translated)

    def test_truncation_error_and_duplicate_json_keys_rejected(self):
        duplicate_json = {"choices": [{"finish_reason": "stop", "message": {
            "content": '{"items":[],"items":[]}'}}]}
        invalid = [completion(self.items, "length"), {"error": {"message": "failure"}},
                   duplicate_json, {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]}]
        for response in invalid:
            with self.subTest(response=response), self.assertRaises(TranslationError):
                self.translator(lambda request: response).translate(self.cues)

    def test_cache_reuse_and_changed_source_or_model_invalidation(self):
        calls = []
        def transport(request):
            calls.append(request)
            return completion(self.items)
        first = self.translator(transport)
        result = first.translate(self.cues)
        second = self.translator(lambda request: self.fail("Cache must avoid network calls"))
        self.assertEqual(second.translate(self.cues), result)
        self.assertEqual(second.cached_batches, 1)
        self.assertEqual(len(calls), 1)
        # Timings are absent from the translation hash; translated words remain reusable.
        retimed = [Cue(c.index, c.start_ms + 100, c.end_ms + 100, c.text) for c in self.cues]
        self.assertEqual(second.translate(retimed), result)
        changed = [Cue(1, 0, 1000, "今日は晴れ"), self.cues[1]]
        self.translator(transport).translate(changed)
        self.translator(transport, model="deepseek-v4-pro").translate(self.cues)
        self.assertEqual(len(calls), 3)

    def test_progress_reports_cue_counts_for_new_and_cached_batches(self):
        events = []
        def transport(request):
            identifier = json.loads(request["messages"][1]["content"])["items"][0]["id"]
            return completion([item for item in self.items if item["id"] == identifier])
        translator = self.translator(transport, max_cues=1, progress=lambda done, total: events.append((done, total)))
        translator.translate(self.cues)
        self.assertEqual(events, [(1, 2), (2, 2)])
        events.clear()
        translator.translate(self.cues)
        self.assertEqual(events, [(1, 2), (2, 2)])
        self.assertEqual(translator.cached_batches, 2)

    def test_cache_crash_never_leaves_partial_cache(self):
        translator = self.translator(lambda request: completion(self.items))
        with patch("subtitle_io.os.replace", side_effect=OSError("simulated interruption")):
            with self.assertRaises(TranslationResponseError) as failure:
                translator.translate(self.cues)
        self.assertEqual(failure.exception.reason, "cache_error")
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])
        result = translator.translate(self.cues)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(list(Path(self.directory.name).glob("*.json"))), 1)

    def test_legacy_cache_reuse_without_forced_json_mode(self):
        # Captured with these fixtures before response_format was removed.
        # A constant old key detects accidental prompt/hash incompatibility.
        legacy_key = "3fd762dcf69ada0c671327f31b59b9d0ed2b588e5dea9445b1720a513ba00e1c"
        path = Path(self.directory.name) / (legacy_key + ".json")
        path.write_text(json.dumps({"version": 1, "key": legacy_key,
                                   "result": {"items": self.items}}, ensure_ascii=False),
                        encoding="utf-8")
        translator = self.translator(lambda request: self.fail("Legacy cache must avoid API calls"))
        result = translator.translate(self.cues)
        self.assertEqual(result, {item["id"]: item["text"] for item in self.items})
        self.assertEqual(translator.cached_batches, 1)

    def test_single_cue_length_retries_without_caching_repeated_output(self):
        calls = []
        def transport(request):
            calls.append(1)
            return {"choices": [{"finish_reason": "length", "message": {
                "content": "x" * 256}}]}
        translator = self.translator(transport)
        with self.assertRaises(TranslationResponseError) as failure:
            translator.translate(self.cues[:1])
        self.assertEqual(failure.exception.reason, "length")
        self.assertEqual(len(calls), 3)
        self.assertEqual(translator.completed_cues, 0)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_repetition_splits_batch_and_saves_only_valid_child_results(self):
        calls = []
        progress = []
        def request_completion(api_key, request, **kwargs):
            identifiers = [item["id"] for item in json.loads(request["messages"][1]["content"])["items"]]
            calls.append(identifiers)
            if len(identifiers) > 1:
                raise StreamingAPIError("repetition", metadata={"content_chars": 2048})
            return completion([item for item in self.items if item["id"] in identifiers])
        translator = DeepSeekTranslator("offline-test-key", cache_dir=self.directory.name,
                                        sleep=lambda _: None,
                                        progress=lambda done, total: progress.append((done, total)))
        with patch("subtitle_io.request_completion", side_effect=request_completion):
            result = translator.translate(self.cues)
        self.assertEqual(calls, [[1, 3], [1], [3]])
        self.assertEqual(result, {item["id"]: item["text"] for item in self.items})
        self.assertEqual(progress, [(1, 2), (2, 2)])
        source_by_id = {cue.index: cue for cue in self.cues}
        for path in Path(self.directory.name).glob("*.json"):
            if path.name.endswith(".split.json"):
                continue
            envelope = json.loads(path.read_text(encoding="utf-8"))
            saved = envelope["result"]["items"]
            render_srt([source_by_id[item["id"]] for item in saved],
                       {item["id"]: item["text"] for item in saved})

    def test_length_splits_batch_before_repeating_whole_request(self):
        calls = []
        def transport(request):
            identifiers = [item["id"] for item in json.loads(request["messages"][1]["content"])["items"]]
            calls.append(identifiers)
            if len(identifiers) > 1:
                return completion(self.items, "length")
            return completion([item for item in self.items if item["id"] in identifiers])
        translator = self.translator(transport)
        result = translator.translate(self.cues)
        self.assertEqual(calls, [[1, 3], [1], [3]])
        self.assertEqual(result, {item["id"]: item["text"] for item in self.items})

    def test_single_cue_repetition_stops_without_skipping_or_caching(self):
        calls = []
        def request_completion(api_key, request, **kwargs):
            calls.append(1)
            raise StreamingAPIError("repetition", metadata={"content_chars": 2048})
        translator = DeepSeekTranslator("offline-test-key", cache_dir=self.directory.name,
                                        sleep=lambda _: None)
        with patch("subtitle_io.request_completion", side_effect=request_completion):
            with self.assertRaises(TranslationResponseError) as failure:
                translator.translate(self.cues[:1])
        self.assertEqual(failure.exception.reason, "repetition")
        self.assertEqual(len(calls), 3)
        self.assertEqual(translator.completed_cues, 0)
        self.assertIn("不会跳过", str(failure.exception))
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_waiting_reports_statistics_without_completing_partial_output(self):
        events = []
        def request_completion(api_key, request, **kwargs):
            kwargs["waiting"]({"elapsed_seconds": 7.4, "content_chars": 12,
                               "unexpected": "must not be logged"})
            self.assertEqual(translator.completed_cues, 0)
            self.assertEqual(list(Path(self.directory.name).iterdir()), [])
            return completion(self.items)
        translator = DeepSeekTranslator("offline-test-key", cache_dir=self.directory.name,
                                        sleep=lambda _: None, status=events.append)
        with patch("subtitle_io.request_completion", side_effect=request_completion):
            result = translator.translate(self.cues)
        waiting = [event for event in events if event["status"] == "waiting"]
        self.assertEqual(len(waiting), 1)
        self.assertEqual(waiting[0]["completed_cues"], 0)
        self.assertEqual(waiting[0]["elapsed_seconds"], 7)
        self.assertEqual(waiting[0]["received_chars"], 12)
        self.assertNotIn("unexpected", waiting[0])
        self.assertEqual(result, {item["id"]: item["text"] for item in self.items})

    def test_refusal_and_content_filter_stop_once_without_splitting(self):
        for number, reason in enumerate(("refusal", "content_filter")):
            calls = []
            cache = Path(self.directory.name) / str(number)
            def transport(request):
                calls.append(1)
                response = completion(self.items, "length" if reason == "refusal" else "content_filter")
                if reason == "refusal":
                    response["choices"][0]["message"]["refusal"] = "offline refusal"
                return response
            translator = DeepSeekTranslator("offline-test-key", cache_dir=cache,
                                            transport=transport, sleep=lambda _: None)
            with self.subTest(reason=reason), self.assertRaises(TranslationResponseError) as failure:
                translator.translate(self.cues)
            self.assertEqual(failure.exception.reason, reason)
            self.assertEqual(len(calls), 1)
            self.assertEqual(list(cache.glob("*.json")), [])

    def test_stream_errors_preserve_known_refusal_and_filter_without_retry(self):
        flags = [({"refusal_present": True}, "refusal"),
                 ({"finish_reason": "content_filter"}, "content_filter"),
                 ({"refusal_present": True, "finish_reason": "content_filter"}, "refusal")]
        for stream_reason in ("network", "invalid_format"):
            for number, (metadata, expected) in enumerate(flags):
                cache = Path(self.directory.name) / f"{stream_reason}-{number}"
                calls = []
                def request_completion(api_key, request, **kwargs):
                    calls.append(1)
                    raise StreamingAPIError(stream_reason, metadata=metadata)
                translator = DeepSeekTranslator("offline-test-key", cache_dir=cache,
                                                sleep=lambda _: None)
                with self.subTest(stream_reason=stream_reason, flag=expected):
                    with patch("subtitle_io.request_completion", side_effect=request_completion):
                        with self.assertRaises(TranslationResponseError) as failure:
                            translator.translate(self.cues)
                    self.assertEqual(failure.exception.reason, expected)
                    self.assertFalse(failure.exception.retryable)
                    self.assertFalse(failure.exception.splittable)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(translator.completed_cues, 0)
                    self.assertEqual(list(cache.glob("*.json")), [])

    def test_cancellation_after_response_keeps_successful_cache(self):
        cancelled = [False]
        def cancel_check():
            if cancelled[0]:
                raise KeyboardInterrupt
        def transport(request):
            cancelled[0] = True
            return completion(self.items)
        translator = self.translator(transport, cancel_check=cancel_check)
        with self.assertRaises(KeyboardInterrupt):
            translator.translate(self.cues)
        self.assertEqual(translator.completed_cues, len(self.cues))
        resumed = self.translator(lambda request: self.fail("Successful response must be cached before cancellation"))
        self.assertEqual(resumed.translate(self.cues), {item["id"]: item["text"] for item in self.items})

    def test_periodic_cue_restores_original_id_timeline_and_all_occurrences(self):
        source = Cue(73, 4200, 5800, "Prefix" + "あい" * 111 + "う")
        sent = []
        def transport(request):
            items = json.loads(request["messages"][1]["content"])["items"]
            sent.append(items)
            return completion([{"id": 1, "text": "译前："},
                               {"id": 2, "text": "甲乙"},
                               {"id": 3, "text": "译尾"}])
        translator = self.translator(transport)
        translated = translator.translate([source])
        expected = "译前：" + "甲乙" * 111 + "译尾"
        self.assertEqual(sent, [[{"id": 1, "text": "Prefix"},
                                 {"id": 2, "text": "あい"}, {"id": 3, "text": "う"}]])
        self.assertEqual(translated, {73: expected})
        rendered = parse_srt(render_srt([source], translated))
        self.assertEqual(rendered, [Cue(73, 4200, 5800, expected)])
        saved_paths = list(Path(self.directory.name).glob("*.json"))
        self.assertEqual(len(saved_paths), 1)
        saved = json.loads(saved_paths[0].read_text(encoding="utf-8"))["result"]["items"]
        self.assertEqual(saved, [{"id": 73, "text": expected}])
        replay = self.translator(lambda request: self.fail("Reconstructed original cue must replay from cache"))
        self.assertEqual(replay.translate([source]), translated)

    def test_periodic_wire_id_or_tag_errors_do_not_save_original_cue(self):
        source = Cue(73, 0, 1000, "Prefix" + "あい" * 111 + "う")
        invalid = [
            [{"id": 73, "text": "甲"}, {"id": 2, "text": "乙"}, {"id": 3, "text": "丙"}],
            [{"id": 1, "text": "甲"}, {"id": 2, "text": "乙"}],
            [{"id": 1, "text": "甲"}, {"id": 2, "text": "<i>乙</i>"}, {"id": 3, "text": "丙"}],
        ]
        for number, items in enumerate(invalid):
            calls = []
            cache = Path(self.directory.name) / str(number)
            def transport(request):
                calls.append(1)
                return completion(items)
            translator = DeepSeekTranslator("offline-test-key", cache_dir=cache,
                                            transport=transport, sleep=lambda _: None)
            with self.subTest(case=number):
                with self.assertRaises(TranslationResponseError) as failure:
                    translator.translate([source])
                self.assertEqual(failure.exception.reason, "invalid_format")
                self.assertEqual(len(calls), 3)
                self.assertEqual(translator.completed_cues, 0)
                self.assertEqual(list(cache.glob("*.json")), [])

    def test_periodic_unit_expansion_is_rejected_before_reconstruction(self):
        source = Cue(73, 0, 1000, "あ" * 80 + "う")
        calls = []
        def transport(request):
            calls.append(1)
            return completion([{"id": 1, "text": "译" * 257}, {"id": 2, "text": "尾"}])
        translator = self.translator(transport)
        with self.assertRaises(TranslationResponseError) as failure:
            translator.translate([source])
        self.assertEqual(failure.exception.reason, "invalid_format")
        self.assertEqual(len(calls), 3)
        self.assertEqual(translator.completed_cues, 0)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_periodic_cue_refusal_or_filter_stops_once_without_cache(self):
        source = Cue(73, 0, 1000, "あい" * 111 + "う")
        for number, reason in enumerate(("refusal", "content_filter")):
            calls = []
            cache = Path(self.directory.name) / str(number)
            def transport(request):
                calls.append(1)
                response = completion([], "stop" if reason == "refusal" else "content_filter")
                if reason == "refusal":
                    response["choices"][0]["message"]["refusal"] = "offline refusal"
                return response
            translator = DeepSeekTranslator("offline-test-key", cache_dir=cache,
                                            transport=transport, sleep=lambda _: None)
            with self.subTest(reason=reason):
                with self.assertRaises(TranslationResponseError) as failure:
                    translator.translate([source])
                self.assertEqual(failure.exception.reason, reason)
                self.assertEqual(len(calls), 1)
                self.assertEqual(translator.completed_cues, 0)
                self.assertEqual(list(cache.glob("*.json")), [])

    def test_periodic_cue_splits_parent_then_reuses_completed_parent_cache(self):
        cues = [Cue(73, 0, 1000, "あい" * 111 + "う"), Cue(91, 1000, 2000, "ordinary source")]
        sent = []
        def transport(request):
            items = json.loads(request["messages"][1]["content"])["items"]
            sent.append(items)
            if items[0]["id"] == 91:
                return completion([{"id": 91, "text": "普通翻译"}])
            return completion([{"id": 1, "text": "甲乙"}, {"id": 2, "text": "丙"}])
        translator = self.translator(transport)
        translated = translator.translate(cues)
        self.assertEqual(sent, [[{"id": 1, "text": "あい"}, {"id": 2, "text": "う"}],
                                [{"id": 91, "text": "ordinary source"}]])
        self.assertEqual(translated, {73: "甲乙" * 111 + "丙", 91: "普通翻译"})
        replay = self.translator(lambda request: self.fail("Completed parent cache must avoid API calls"))
        self.assertEqual(replay.translate(cues), translated)
        self.assertEqual(replay.cached_batches, 1)

    def test_completed_batches_resume_after_failure(self):
        calls = []
        def transport(request):
            items = json.loads(request["messages"][1]["content"])["items"]
            calls.append(items[0]["id"])
            if items[0]["id"] == 3:
                raise TransportError("simulated timeout")
            return completion(self.items[:1])
        with self.assertRaises(TransportError):
            self.translator(transport, max_cues=1).translate(self.cues)
        self.assertEqual(calls, [1, 3, 3, 3])
        resumed_calls = []
        def resumed(request):
            identifier = json.loads(request["messages"][1]["content"])["items"][0]["id"]
            resumed_calls.append(identifier)
            return completion([item for item in self.items if item["id"] == identifier])
        resumed_translator = self.translator(resumed, max_cues=1)
        self.assertEqual(resumed_translator.translate(self.cues), {item["id"]: item["text"] for item in self.items})
        self.assertEqual(resumed_calls, [3])
        self.assertEqual(resumed_translator.cached_batches, 1)

    def test_retry_429_5xx_but_stop_on_auth_and_balance_errors(self):
        for status in (429, 500, 503):
            calls = []
            def retryable(request):
                calls.append(status)
                if len(calls) < 3:
                    raise TransportError("simulated HTTP failure", status=status)
                return completion(self.items)
            with self.subTest(status=status):
                # Use a separate cache per status so each case exercises the transport.
                translator = DeepSeekTranslator("offline-test-key", cache_dir=Path(self.directory.name) / str(status),
                                                transport=retryable, sleep=lambda _: None)
                self.assertEqual(len(translator.translate(self.cues)), 2)
                self.assertEqual(len(calls), 3)
        for status in (401, 402, 403, 400):
            calls = []
            def permanent(request):
                calls.append(status)
                raise TransportError("simulated HTTP failure", status=status)
            with self.subTest(status=status), self.assertRaises(TransportError):
                self.translator(permanent).translate(self.cues)
            self.assertEqual(len(calls), 1)

    def test_injected_http_error_keeps_permanent_status(self):
        calls = []
        def transport(request):
            calls.append(1)
            raise urllib.error.HTTPError("https://api.deepseek.com/chat/completions", 401,
                                         "Unauthorized", {}, None)
        with self.assertRaises(TransportError) as failure:
            self.translator(transport).translate(self.cues)
        self.assertEqual(failure.exception.status, 401)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
