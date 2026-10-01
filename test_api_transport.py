"""Offline synthetic transport regressions; never call the real API.

Run from the tool directory with:
    python -B -m unittest test_api_transport

All text and credentials below are synthetic fixtures.  Fake child processes
exercise ownership, cancellation and deadlines without networking.  Worker
tests replace urllib's opener before entering the worker.
"""

from __future__ import annotations

from email.message import Message
import io
import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import api_transport as transport


def event(content=None, finish=None, refusal=None, usage=None, choices=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if refusal is not None:
        delta["refusal"] = refusal
    body = {"choices": choices if choices is not None else [
        {"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return ("data: " + json.dumps(body, ensure_ascii=False) + "\n\n").encode()


def complete(content="ok", finish="stop"):
    return (event(content) + event("", finish, usage={"completion_tokens": 1})
            + b"data: [DONE]\n\n")


def run_fake(code, deadline=2, cancel=None, waiting=None):
    return transport._run_owned_worker(
        b"{}\n", [sys.executable, "-B", "-u", "-c", code], deadline=deadline,
        cancel_check=cancel, waiting=waiting)


def worker_with_close_failure(raw):
    """Use only an in-memory response and an opener stub, with no network."""
    class Response:
        status = 200

        def __init__(self):
            self.headers = Message()
            self.headers["Content-Type"] = "text/event-stream"
            self.chunks = iter([raw])

        def read1(self, size):
            return next(self.chunks, b"")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            raise OSError("synthetic close failure")

    output = io.BytesIO()
    payload = json.dumps({"api_key": "synthetic-only", "body": {"messages": []},
                          "idle_timeout": 1}).encode() + b"\n"
    opener = SimpleNamespace(open=lambda *args, **kwargs: Response())
    with (patch.object(transport.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(payload))),
          patch.object(transport.sys, "stdout", SimpleNamespace(buffer=output)),
          patch.object(transport.urllib.request, "build_opener", return_value=opener)):
        exit_code = transport._worker()
    return exit_code, [json.loads(line) for line in output.getvalue().splitlines()]


class TransportRegressionTests(unittest.TestCase):
    def test_complete_usage(self):
        result = transport.parse_sse([complete()])
        self.assertEqual(result["usage"]["completion_tokens"], 1)

    def test_utf8_bom_crlf(self):
        raw = (b"\xef\xbb\xbf: keep-alive\r\n\r\n"
               + complete("\u4e2d\u6587").replace(b"\n", b"\r\n"))
        result = transport.parse_sse([raw[i:i + 1] for i in range(len(raw))])
        self.assertEqual(result["choices"][0]["message"]["content"], "\u4e2d\u6587")

    def test_multiline(self):
        raw = (b'data: {\ndata: "choices":[{"index":0,"delta":{"content":"ok"},'
               b'"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        result = transport.parse_sse([raw])
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")

    def test_legacy_usage(self):
        raw = (event("ok", "stop") + event(choices=[], usage={"total_tokens": 7})
               + b"data: [DONE]\n\n")
        self.assertEqual(transport.parse_sse([raw])["usage"]["total_tokens"], 7)

    def test_cr_only(self):
        result = transport.parse_sse([complete().replace(b"\n", b"\r")])
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")

    def test_no_reasoning_mix(self):
        raw = (b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"private",'
               b'"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        result = transport.parse_sse([raw])
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")

    def test_missing_done(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([event("ok", "stop")])
        self.assertEqual(caught.exception.reason, "network")

    def test_unterminated_done(self):
        with self.assertRaises(transport.StreamingAPIError):
            transport.parse_sse([event("ok", "stop") + b"data: [DONE]"])

    def test_missing_finish(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([event("ok") + b"data: [DONE]\n\n"])
        self.assertEqual(caught.exception.reason, "invalid_format")

    def test_same_char(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([complete("x" * 1025)])
        self.assertEqual(caught.exception.reason, "repetition")
        self.assertEqual(caught.exception.metadata["longest_char_run"], 1025)

    def test_period(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([complete("abc" * 700)])
        self.assertEqual(caught.exception.reason, "repetition")

    def test_source_threshold(self):
        limits = transport.derive_limits({"messages": [{"role": "user", "content":
            json.dumps({"items": [{"id": 1, "text": "x" * 300}]})}]})
        self.assertEqual(limits.max_same_char_run, 1800)
        transport.parse_sse([complete("x" * 1100)], limits)

    def test_filter_no_repeat(self):
        result = transport.parse_sse([
            event("x" * 3000, "content_filter") + b"data: [DONE]\n\n"])
        self.assertEqual(result["choices"][0]["finish_reason"], "content_filter")

    def test_refusal_no_repeat(self):
        result = transport.parse_sse([
            event("x" * 3000, "stop", refusal="refused") + b"data: [DONE]\n\n"])
        self.assertEqual(result["choices"][0]["message"]["refusal"], "refused")

    def test_safe_progress(self):
        reports = []
        transport.parse_sse([complete("private fixture")], progress=reports.append)
        self.assertNotIn("private", repr(reports))
        self.assertEqual(reports[-1]["content_whitespace_chars"], 1)

    def test_metadata_guards(self):
        result = transport._safe_metadata({
            "finish_reason": [], "content_chars": 10 ** 1000, "body": "private"})
        self.assertEqual(result, {})

    def test_sticky_merge(self):
        result = transport._merge_metadata(
            {"finish_reason": "content_filter", "refusal_present": True},
            {"finish_reason": "unknown", "refusal_present": False})
        self.assertEqual(result["finish_reason"], "content_filter")
        self.assertTrue(result["refusal_present"])

    def test_filter_network_read(self):
        def broken():
            yield event("", finish="content_filter")
            raise TimeoutError("private network error")

        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse(broken())
        self.assertEqual(caught.exception.reason, "network")
        self.assertEqual(caught.exception.metadata["finish_reason"], "content_filter")
        self.assertNotIn("private", str(caught.exception))

    def test_refusal_utf8_error(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([event(refusal="refused"), b"\xff"])
        self.assertTrue(caught.exception.metadata["refusal_present"])
        self.assertEqual(caught.exception.reason, "invalid_format")

    def test_filter_line_limit(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([event("", finish="content_filter"), b"x" * 501],
                                transport.StreamLimits(max_event_chars=500))
        self.assertEqual(caught.exception.metadata["finish_reason"], "content_filter")

    def test_refusal_stream_limit(self):
        first = event(refusal="refused")
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([first, b"123456"],
                                transport.StreamLimits(max_stream_chars=len(first) + 5))
        self.assertTrue(caught.exception.metadata["refusal_present"])

    def test_filter_invalid_json(self):
        with self.assertRaises(transport.StreamingAPIError) as caught:
            transport.parse_sse([event("", finish="content_filter"), b"data: invalid\n\n"])
        self.assertEqual(caught.exception.metadata["finish_reason"], "content_filter")

    def test_worker_post_done_close_error(self):
        exit_code, messages = worker_with_close_failure(
            event("", finish="content_filter") + b"data: [DONE]\n\n")
        self.assertEqual(exit_code, 1)
        self.assertEqual(messages[-1]["metadata"]["finish_reason"], "content_filter")
        self.assertNotIn("synthetic-only", repr(messages))
        self.assertNotIn("synthetic close", repr(messages))

    def test_parent_empty_error_preserves_flags(self):
        code = ('import sys,json; sys.stdin.readline(); '
                'print(json.dumps({"type":"progress","metadata":{"refusal_present":True,'
                '"finish_reason":"content_filter"}}),flush=True); '
                'print(json.dumps({"type":"error","reason":"network","metadata":{}}),flush=True)')
        with self.assertRaises(transport.StreamingAPIError) as caught:
            run_fake(code)
        self.assertTrue(caught.exception.metadata["refusal_present"])
        self.assertEqual(caught.exception.metadata["finish_reason"], "content_filter")

    def test_thread_start_cleanup(self):
        for fail_at in (1, 2):
            with self.subTest(fail_at=fail_at):
                owned = []
                calls = [0]
                real_popen = subprocess.Popen
                real_start = threading.Thread.start

                def record(*args, **kwargs):
                    child = real_popen(*args, **kwargs)
                    owned.append(child)
                    return child

                def start(thread):
                    calls[0] += 1
                    if calls[0] == fail_at:
                        raise RuntimeError("synthetic thread resource failure")
                    return real_start(thread)

                with (patch.object(transport.subprocess, "Popen", side_effect=record),
                      patch.object(transport.threading.Thread, "start", new=start)):
                    with self.assertRaises(transport.StreamingAPIError) as caught:
                        run_fake("import time; time.sleep(30)")
                self.assertEqual(caught.exception.reason, "network")
                self.assertEqual(len(owned), 1)
                self.assertIsNotNone(owned[0].poll())

    def test_hard_deadline_cleanup(self):
        started = time.monotonic()
        with self.assertRaises(transport.StreamingAPIError) as caught:
            run_fake("import sys,time; sys.stdin.readline(); time.sleep(30)", deadline=.2)
        self.assertEqual(caught.exception.reason, "deadline")
        self.assertLess(time.monotonic() - started, 3)

    def test_cancel_cleanup(self):
        def cancel():
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            run_fake("import sys,time; sys.stdin.readline(); time.sleep(30)", cancel=cancel)

    def test_done_settle_result_priority(self):
        code = ('import sys,json,time; sys.stdin.readline(); '
                'print(json.dumps({"type":"progress","metadata":{"stream_done":True,'
                '"finish_reason":"stop","content_chars":2}}),flush=True); time.sleep(.2); '
                'print(json.dumps({"type":"result","result":{"choices":[{"message":'
                '{"content":"ok"},"finish_reason":"stop"}]}}),flush=True)')
        seen_done = threading.Event()
        real_merge = transport._merge_metadata

        def observe(*values):
            result = real_merge(*values)
            if result.get("stream_done"):
                seen_done.set()
            return result

        def cancel():
            if seen_done.is_set():
                raise KeyboardInterrupt

        with patch.object(transport, "_merge_metadata", side_effect=observe):
            result = run_fake(code, cancel=cancel)
        self.assertTrue(seen_done.is_set())
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")

    def test_done_settle_is_bounded(self):
        code = ('import sys,json,time; sys.stdin.readline(); '
                'print(json.dumps({"type":"progress","metadata":{"stream_done":True,'
                '"finish_reason":"stop"}}),flush=True); time.sleep(30)')
        started = time.monotonic()
        with self.assertRaises(transport.StreamingAPIError) as caught:
            run_fake(code)
        self.assertEqual(caught.exception.reason, "network")
        self.assertLess(time.monotonic() - started, 3)

    def test_result_precedes_close_failure(self):
        _, messages = worker_with_close_failure(
            event("fixture", finish="stop") + b"data: [DONE]\n\n")
        kinds = [message["type"] for message in messages]
        results = [message for message in messages if message["type"] == "result"]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["result"]["choices"][0]["message"]["content"], "fixture")
        self.assertLess(kinds.index("result"), kinds.index("error"))
        self.assertNotIn("synthetic-only", repr(messages))


if __name__ == "__main__":
    unittest.main()
