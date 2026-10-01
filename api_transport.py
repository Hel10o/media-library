"""Cancellable, bounded DeepSeek SSE transport using only the standard library.

Credentials and response text cross private pipes only.  An owned worker process
contains blocking DNS, proxy, TLS and HTTP operations, so a deadline or user
cancellation can stop that request without leaving a background API call alive.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping
import urllib.error
import urllib.request


ENDPOINT = "https://api.deepseek.com/chat/completions"
_REASONS = frozenset({"network", "deadline", "repetition", "invalid_format", "http_error"})
_FINISH_REASONS = frozenset({"stop", "length", "content_filter", "tool_calls",
                            "insufficient_system_resource", "aborted", "unknown"})
_SAFE_FIELDS = frozenset({"elapsed_seconds", "content_chars", "event_count",
                         "finish_reason", "refusal_present", "stream_done",
                         "longest_char_run", "content_whitespace_chars"})
_MAX_PIPE_LINE = 4_000_000
_MAX_INPUT_BYTES = 20_000_000


def _safe_metadata(value: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if not isinstance(value, Mapping):
        return result
    for key in _SAFE_FIELDS:
        item = value.get(key)
        if key == "finish_reason":
            if isinstance(item, str) and item in _FINISH_REASONS:
                result[key] = item
        elif key in {"refusal_present", "stream_done"}:
            if type(item) is bool:
                result[key] = item
        elif type(item) is int and 0 <= item <= 1_000_000_000_000:
            result[key] = item
        elif type(item) is float and math.isfinite(item) and 0 <= item <= 1_000_000_000_000:
            result[key] = item
    return result


def _merge_metadata(*values: Any) -> dict[str, Any]:
    """Observed filtering and refusal flags are sticky across all error layers."""
    result: dict[str, Any] = {}
    filtered = False
    refused = False
    done = False
    for value in values:
        safe = _safe_metadata(value)
        filtered = filtered or safe.get("finish_reason") == "content_filter"
        refused = refused or safe.get("refusal_present") is True
        done = done or safe.get("stream_done") is True
        result.update(safe)
    if filtered:
        result["finish_reason"] = "content_filter"
    if refused:
        result["refusal_present"] = True
    if done:
        result["stream_done"] = True
    return result


class StreamingAPIError(RuntimeError):
    """A fixed diagnostic that never incorporates an HTTP body or credential."""

    def __init__(self, reason: str, *, status: int | None = None,
                 metadata: Mapping[str, Any] | None = None):
        self.reason = reason if isinstance(reason, str) and reason in _REASONS else "invalid_format"
        self.status = status if type(status) is int and 100 <= status <= 599 else None
        self.metadata = _safe_metadata(metadata)
        super().__init__("DeepSeek streaming request failed: " + self.reason)


@dataclass(frozen=True)
class StreamLimits:
    max_content_chars: int = 500_000
    max_same_char_run: int = 1024
    short_period_chars: int = 2048
    max_event_chars: int = 3_500_000
    max_stream_chars: int = 20_000_000


def derive_limits(body: Mapping[str, Any]) -> StreamLimits:
    """Scale only technical repetition thresholds from source text statistics."""
    texts: list[str] = []
    messages = body.get("messages", [])
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            try:
                decoded = json.loads(content)
            except (ValueError, TypeError):
                decoded = None
            items = decoded.get("items") if isinstance(decoded, dict) else None
            if isinstance(items, list):
                texts.extend(item["text"] for item in items
                             if isinstance(item, dict) and isinstance(item.get("text"), str))
            else:
                texts.append(content)
    longest = 0
    for text in texts:
        previous = None
        run = 0
        for character in text:
            run = run + 1 if character == previous else 1
            previous = character
            longest = max(longest, run)
    return StreamLimits(max_same_char_run=max(1024, longest * 6),
                        short_period_chars=max(2048, sum(map(len, texts)) * 6))


def _stream_lines(chunks: Iterable[bytes | str], limit: int,
                  total_limit: int) -> Iterable[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffered = ""
    first = True
    consumed = 0

    def consume(text: str) -> list[str]:
        nonlocal buffered, first, consumed
        consumed += len(text)
        if consumed > total_limit:
            raise StreamingAPIError("invalid_format")
        if first and text:
            text = text.removeprefix("\ufeff")
            first = False
        buffered += text
        lines: list[str] = []
        start = 0
        index = 0
        while index < len(buffered):
            character = buffered[index]
            if character not in "\r\n":
                index += 1
                continue
            if character == "\r" and index + 1 == len(buffered):
                break
            lines.append(buffered[start:index])
            index += 2 if character == "\r" and buffered[index + 1:index + 2] == "\n" else 1
            start = index
        buffered = buffered[start:]
        if len(buffered) > limit or any(len(line) > limit for line in lines):
            raise StreamingAPIError("invalid_format")
        return lines

    try:
        for chunk in chunks:
            if isinstance(chunk, bytes):
                text = decoder.decode(chunk)
            elif isinstance(chunk, str):
                text = chunk
            else:
                raise StreamingAPIError("invalid_format")
            yield from consume(text)
        yield from consume(decoder.decode(b"", final=True))
    except UnicodeError:
        raise StreamingAPIError("invalid_format") from None
    if buffered.endswith("\r"):
        yield buffered[:-1]
    elif buffered:
        # A final unterminated line does not complete its SSE event.
        yield buffered


def _has_short_period(text: str, threshold: int) -> bool:
    if len(text) < threshold:
        return False
    tail = text[-threshold:]
    sample = tail[-256:]
    for period in range(2, 65):
        if all(sample[index] == sample[index - period]
               for index in range(period, len(sample))):
            if all(tail[index] == tail[index - period]
                   for index in range(period, len(tail))):
                return True
    return False


def parse_sse(response_iter: Iterable[bytes | str], limits: StreamLimits | None = None,
              progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Parse arbitrary SSE byte chunks; never expose text through progress.

    A complete stream requires both a non-null finish reason and a dispatched
    [DONE] event.  Non-stop reasons are returned intact for the caller to classify.
    """
    limits = limits or StreamLimits()
    if not isinstance(limits, StreamLimits) or not 1 <= limits.max_content_chars <= 500_000:
        raise StreamingAPIError("invalid_format")
    pieces: list[str] = []
    refusal_parts: list[str] = []
    count = 0
    events = 0
    finish: str | None = None
    usage: Any = None
    identifier: str | None = None
    model: str | None = None
    same_character: str | None = None
    same_run = 0
    longest_run = 0
    whitespace_chars = 0
    last_period_check = 0
    data_lines: list[str] = []
    event_chars = 0
    refusal_count = 0

    def metadata(done: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {"content_chars": count, "event_count": events,
                                  "refusal_present": bool(refusal_parts), "stream_done": done,
                                  "longest_char_run": longest_run,
                                  "content_whitespace_chars": whitespace_chars}
        if finish is not None:
            result["finish_reason"] = finish
        return result

    def fail(reason: str) -> None:
        raise StreamingAPIError(reason, metadata=metadata())

    def contextual_lines() -> Iterable[str]:
        lines = iter(_stream_lines(response_iter, limits.max_event_chars, limits.max_stream_chars))
        while True:
            try:
                line = next(lines)
            except StopIteration:
                return
            except StreamingAPIError as exc:
                raise StreamingAPIError(exc.reason, status=exc.status,
                                        metadata=_merge_metadata(metadata(), exc.metadata)) from None
            except Exception:
                # Socket reads can fail after a refusal/filter was already seen.
                raise StreamingAPIError("network", metadata=metadata()) from None
            yield line

    for line in contextual_lines():
        if line:
            if line.startswith(":"):
                continue
            field, separator, value = line.partition(":")
            if field == "data":
                if separator and value.startswith(" "):
                    value = value[1:]
                event_chars += len(value)
                if event_chars > limits.max_event_chars:
                    fail("invalid_format")
                data_lines.append(value)
            continue
        if not data_lines:
            continue
        data = "\n".join(data_lines)
        data_lines = []
        event_chars = 0
        if data == "[DONE]":
            if finish is None:
                fail("invalid_format")
            message: dict[str, Any] = {"role": "assistant", "content": "".join(pieces)}
            if refusal_parts:
                message["refusal"] = "".join(refusal_parts)
            result: dict[str, Any] = {"choices": [{"index": 0, "message": message,
                                                   "finish_reason": finish}]}
            if usage is not None:
                result["usage"] = usage
            if identifier is not None:
                result["id"] = identifier
            if model is not None:
                result["model"] = model
            if progress is not None:
                progress(metadata(True))
            return result
        try:
            chunk = json.loads(data)
        except (ValueError, TypeError):
            fail("invalid_format")
        if not isinstance(chunk, dict) or "error" in chunk:
            fail("invalid_format")
        events += 1
        if isinstance(chunk.get("id"), str):
            identifier = chunk["id"]
        if isinstance(chunk.get("model"), str):
            model = chunk["model"]
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            fail("invalid_format")
        selected = [choice for choice in choices if isinstance(choice, dict) and choice.get("index") == 0]
        if len(selected) > 1:
            fail("invalid_format")
        if selected:
            choice = selected[0]
            reported_finish = choice.get("finish_reason")
            if reported_finish is not None:
                if not isinstance(reported_finish, str):
                    fail("invalid_format")
                reported_finish = reported_finish if reported_finish in _FINISH_REASONS else "unknown"
                if finish is not None and finish != reported_finish:
                    fail("invalid_format")
                finish = reported_finish
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                fail("invalid_format")
            refusal = delta.get("refusal")
            if refusal is not None:
                if not isinstance(refusal, str):
                    fail("invalid_format")
                refusal_count += len(refusal)
                if refusal:
                    refusal_parts.append(refusal)
                if refusal_count > limits.max_content_chars:
                    fail("invalid_format")
            content = delta.get("content")
            if content is not None:
                if not isinstance(content, str):
                    fail("invalid_format")
                count += len(content)
                if count > limits.max_content_chars:
                    fail("invalid_format")
                pieces.append(content)
                protected = bool(refusal_parts) or finish == "content_filter"
                for character in content:
                    same_run = same_run + 1 if character == same_character else 1
                    same_character = character
                    longest_run = max(longest_run, same_run)
                    whitespace_chars += int(character.isspace())
                    if not protected and same_run > limits.max_same_char_run:
                        fail("repetition")
                if not protected:
                    if count - last_period_check >= 256:
                        last_period_check = count
                        if _has_short_period("".join(pieces), limits.short_period_chars):
                            fail("repetition")
        if progress is not None:
            progress(metadata())
    fail("network")
    raise AssertionError("unreachable")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: Any,
                         headers: Any, newurl: str) -> None:
        return None


def _emit_private(value: dict[str, Any]) -> None:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    sys.stdout.buffer.write(encoded + b"\n")
    sys.stdout.buffer.flush()


def _worker() -> int:
    """Private child entry point.  stderr and all diagnostics stay text-free."""
    latest_metadata: dict[str, Any] = {}
    try:
        raw = sys.stdin.buffer.readline(_MAX_INPUT_BYTES + 1)
        if len(raw) > _MAX_INPUT_BYTES:
            raise StreamingAPIError("invalid_format")
        payload = json.loads(raw.decode("utf-8"))
        api_key = payload["api_key"]
        body = payload["body"]
        idle_timeout = float(payload["idle_timeout"])
        if not isinstance(api_key, str) or not api_key or not isinstance(body, dict):
            raise StreamingAPIError("invalid_format")
        limits = derive_limits(body)
        streaming_body = dict(body)
        streaming_body["stream"] = True
        streaming_body["stream_options"] = {"include_usage": True}
        request = urllib.request.Request(
            ENDPOINT, data=json.dumps(streaming_body, ensure_ascii=False).encode("utf-8"),
            method="POST", headers={"Content-Type": "application/json; charset=utf-8",
                                    "Accept": "text/event-stream",
                                    "Authorization": "Bearer " + api_key,
                                    "User-Agent": "LocalSubtitlePipeline/1.0"})
        opener = urllib.request.build_opener(_NoRedirect())
        last_progress = 0.0

        def report(metadata: dict[str, Any]) -> None:
            nonlocal last_progress, latest_metadata
            latest_metadata = _merge_metadata(latest_metadata, metadata)
            now = time.monotonic()
            if now - last_progress >= 0.2 or metadata.get("stream_done"):
                last_progress = now
                _emit_private({"type": "progress", "metadata": latest_metadata})

        with opener.open(request, timeout=idle_timeout) as response:
            if response.status != 200:
                raise StreamingAPIError("http_error", status=response.status)
            if response.headers.get_content_type() != "text/event-stream":
                raise StreamingAPIError("invalid_format")
            chunks = iter(lambda: response.read1(4096), b"")
            result = parse_sse(chunks, limits, report)
            # Publish the complete response before potentially blocking socket
            # cleanup.  The parent owns this process and reaps it on return.
            _emit_private({"type": "result", "result": result})
        return 0
    except urllib.error.HTTPError as exc:
        error = StreamingAPIError("http_error", status=exc.code)
        try:
            exc.close()
        except OSError:
            pass
    except StreamingAPIError as exc:
        error = exc
    except (ValueError, TypeError, KeyError, UnicodeError):
        error = StreamingAPIError("invalid_format")
    except Exception:
        error = StreamingAPIError("network")
    _emit_private({"type": "error", "reason": error.reason, "status": error.status,
                   "metadata": _merge_metadata(latest_metadata, error.metadata)})
    return 1


def _run_owned_worker(payload: bytes, command: list[str], *, deadline: float,
                      cancel_check: Callable[[], None] | None,
                      waiting: Callable[[dict[str, Any]], None] | None) -> dict[str, Any]:
    """Own one child throughout; the command contains no request or credential."""
    started = time.monotonic()
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, shell=False,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except OSError:
        raise StreamingAPIError("network") from None
    incoming: queue.Queue[dict[str, Any]] = queue.Queue()

    def write_input() -> None:
        try:
            assert child.stdin is not None
            child.stdin.write(payload)
            child.stdin.flush()
        except (OSError, ValueError):
            incoming.put({"type": "error", "reason": "network"})
        finally:
            if child.stdin is not None:
                try:
                    child.stdin.close()
                except OSError:
                    pass

    def read_output() -> None:
        try:
            assert child.stdout is not None
            while True:
                line = child.stdout.readline(_MAX_PIPE_LINE + 1)
                if not line:
                    break
                if len(line) > _MAX_PIPE_LINE or not line.endswith(b"\n"):
                    incoming.put({"type": "error", "reason": "invalid_format"})
                    return
                try:
                    value = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeError):
                    incoming.put({"type": "error", "reason": "invalid_format"})
                    return
                if not isinstance(value, dict):
                    incoming.put({"type": "error", "reason": "invalid_format"})
                    return
                incoming.put(value)
        except (OSError, ValueError):
            incoming.put({"type": "error", "reason": "network"})
        finally:
            incoming.put({"type": "eof"})

    writer: threading.Thread | None = None
    reader: threading.Thread | None = None
    latest: dict[str, Any] = {"content_chars": 0}
    last_waiting = -math.inf
    pending_error: StreamingAPIError | None = None
    eof = False
    settle_until: float | None = None

    def inspect(value: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal latest, pending_error, eof, settle_until
        kind = value.get("type")
        if kind == "result":
            result = value.get("result")
            if isinstance(result, dict) and isinstance(result.get("choices"), list):
                return result
            pending_error = StreamingAPIError("invalid_format", metadata=latest)
        elif kind == "progress":
            latest = _merge_metadata(latest, value.get("metadata"))
            if latest.get("stream_done") and settle_until is None:
                settle_until = time.monotonic() + 0.5
        elif kind == "error":
            pending_error = StreamingAPIError(value.get("reason", "invalid_format"),
                                              status=value.get("status"),
                                              metadata=_merge_metadata(latest, value.get("metadata")))
        elif kind == "eof":
            eof = True
        else:
            pending_error = StreamingAPIError("invalid_format", metadata=latest)
        return None

    try:
        try:
            writer = threading.Thread(target=write_input, name="DeepSeek request input", daemon=True)
            reader = threading.Thread(target=read_output, name="DeepSeek response pipe", daemon=True)
            writer.start()
            reader.start()
        except (OSError, RuntimeError):
            raise StreamingAPIError("network") from None
        while True:
            # Drain completed results before cancellation or deadline, preserving
            # successful paid responses for the caller's cache-before-cancel path.
            while True:
                try:
                    value = incoming.get_nowait()
                except queue.Empty:
                    break
                result = inspect(value)
                if result is not None:
                    return result
            if pending_error is not None:
                raise pending_error
            if eof:
                raise StreamingAPIError("network", metadata=latest)
            if settle_until is not None and time.monotonic() < settle_until:
                # Inference has finished.  Permit at most half a second for the
                # private result envelope, without sending another API request.
                try:
                    value = incoming.get(timeout=min(0.05, max(0.001, settle_until - time.monotonic())))
                except queue.Empty:
                    continue
                result = inspect(value)
                if result is not None:
                    return result
                continue
            if cancel_check is not None:
                try:
                    cancel_check()
                except BaseException:
                    # Resolve a result that arrived while the cancellation
                    # callback was running before propagating its exception.
                    while True:
                        try:
                            queued = incoming.get_nowait()
                        except queue.Empty:
                            break
                        result = inspect(queued)
                        if result is not None:
                            return result
                    raise
            elapsed = time.monotonic() - started
            if elapsed >= deadline:
                raise StreamingAPIError("deadline", metadata={**latest, "elapsed_seconds": elapsed})
            if settle_until is not None:
                raise StreamingAPIError("network", metadata=latest)
            if waiting is not None and elapsed - last_waiting >= 1.0:
                last_waiting = elapsed
                waiting({**latest, "elapsed_seconds": elapsed})
            try:
                value = incoming.get(timeout=min(0.2, max(0.001, deadline - elapsed)))
            except queue.Empty:
                continue
            result = inspect(value)
            if result is not None:
                return result
    finally:
        # This process has no descendants.  Only its own PID is ever terminated.
        if child.poll() is None:
            child.kill()
        child.wait()
        if writer is not None and writer.ident is not None:
            writer.join()
        if reader is not None and reader.ident is not None:
            reader.join()
        if child.stdin is not None:
            child.stdin.close()
        if child.stdout is not None:
            child.stdout.close()


def request_completion(api_key: str, body: dict[str, Any], *, idle_timeout: float = 30,
                       deadline: float = 90,
                       cancel_check: Callable[[], None] | None = None,
                       waiting: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Return the legacy completion shape, or a text-free classified failure."""
    if not isinstance(api_key, str) or not api_key or not isinstance(body, dict):
        raise StreamingAPIError("invalid_format")
    if (type(idle_timeout) not in {int, float} or type(deadline) not in {int, float}
            or not math.isfinite(idle_timeout) or not math.isfinite(deadline)
            or idle_timeout <= 0 or deadline <= 0):
        raise StreamingAPIError("invalid_format")
    try:
        payload = (json.dumps({"api_key": api_key, "body": body,
                               "idle_timeout": min(idle_timeout, deadline)},
                              ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    except (ValueError, TypeError, UnicodeError):
        raise StreamingAPIError("invalid_format") from None
    if len(payload) > _MAX_INPUT_BYTES:
        raise StreamingAPIError("invalid_format")
    executable = Path(sys.executable)
    if executable.name.casefold() == "pythonw.exe":
        executable = executable.with_name("python.exe")
    command = [str(executable), "-B", "-u", str(Path(__file__).resolve()), "--worker"]
    return _run_owned_worker(payload, command, deadline=float(deadline),
                             cancel_check=cancel_check, waiting=waiting)


if __name__ == "__main__":
    # Importing this module never starts networking or reads credentials.
    if sys.argv[1:] == ["--worker"]:
        raise SystemExit(_worker())
    raise SystemExit(2)
