"""Chinese desktop front end for the local subtitle pipeline (stdlib only)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid


BASE = Path(__file__).resolve().parent
VIDEO_ROOT = BASE.parent
EVENT_PREFIX = "@@SUBTITLE_EVENT@@"
STAGES = ("organize", "recognition", "translation", "upload", "cleanup", "complete")
STAGE_NAMES = {"organize": "归档", "recognition": "声音识别", "translation": "字幕翻译",
               "upload": "上传", "cleanup": "清理", "complete": "完成"}
EVENT_POLL_MS = 80


def normalize_code(value: str) -> str:
    compact = re.sub(r"\s+", "", value.strip().lower()).replace("_", "-")
    match = re.fullmatch(r"([a-z]+)-?([0-9]+)", compact)
    if not match or len(compact) > 63:
        raise ValueError("请填写英文字母加数字，例如 ABC123、ABC_123 或 abc-123。")
    return f"{match[1]}-{match[2]}"


def safe_message(value: object) -> str:
    """Keep credentials out of UI logs, even if an unexpected error contains them."""
    if not isinstance(value, str):
        return ""
    if any(marker in value.lower() for marker in ('"messages"', '"authorization"', '"api_key"')):
        return "请求详情已隐藏。"
    value = re.sub(r"(?i)bearer\s+[^\s,;\"']+", "Bearer [已隐藏]", value)
    value = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[密钥已隐藏]", value)
    value = re.sub(r"(?i)\b(api[_ -]?key|authorization)\s*[:=]\s*[^\s,;]+", r"\1: [已隐藏]", value)
    return value.replace("\x00", "")[:2000]


def configured_video_root() -> Path:
    """Read only the video_root setting for the preview; never read the key file."""
    try:
        local = BASE / "config.local.json"
        if local.is_file():
            settings = json.loads(local.read_text(encoding="utf-8-sig"))
            value = settings.get("video_root") if isinstance(settings, dict) else None
            if isinstance(value, str) and value.strip():
                path = Path(value).expanduser()
                return (path if path.is_absolute() else BASE / path).resolve()
    except (OSError, ValueError, RecursionError):
        pass
    return VIDEO_ROOT


def configured_publish_default() -> bool:
    """Use an optional Boolean publish preference; the GUI selection takes priority."""
    try:
        local = BASE / "config.local.json"
        if local.is_file():
            settings = json.loads(local.read_text(encoding="utf-8-sig"))
            value = settings.get("publish") if isinstance(settings, dict) else None
            if type(value) is bool:
                return value
    except (OSError, ValueError, RecursionError):
        pass
    return True


def python_executable() -> Path:
    current = Path(sys.executable)
    # A console Python is required for the pipeline's stdout pipe; its window is hidden.
    return current.with_name("python.exe") if current.name.lower() == "pythonw.exe" else current


def valid_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def elapsed_text(seconds: float) -> str:
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def write_cancel_marker(path: Path, task_id: str) -> None:
    """Request cancellation only for this GUI task's validated marker path."""
    expected_parent = (BASE / ".work" / "gui").resolve()
    if path.parent.resolve() != expected_parent or path.name != f"{task_id}.cancel":
        raise OSError("取消标记路径校验失败。")
    try:
        with path.open("x", encoding="ascii"):
            pass
    except FileExistsError:
        pass


def drain_pipe(pipe) -> None:
    """Discard output after a reader failure so a child cannot fill its pipe."""
    try:
        while pipe.buffer.read(65536):
            pass
    except (OSError, ValueError):
        # A TextIOWrapper failure may leave the underlying descriptor usable.
        try:
            descriptor = pipe.fileno()
            while os.read(descriptor, 65536):
                pass
        except (OSError, ValueError):
            pass
    finally:
        try:
            pipe.close()
        except (OSError, ValueError):
            pass


class SubtitleApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("字幕流水线")
        root.geometry("900x780")
        root.minsize(760, 650)
        root.configure(background="#f3f5f8")
        root.protocol("WM_DELETE_WINDOW", self._close)
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False
        self.closing = False
        self.poll_id: str | None = None
        self.cancel_requested = False
        self.close_when_idle = False
        self.process: subprocess.Popen[str] | None = None
        self.cancel_file: Path | None = None
        self.task_id: str | None = None
        self.job_dir: Path | None = None
        self.error_message = ""
        self.complete_message = ""
        self.skipped_stages: set[str] = set()
        self.reader_failed = False
        self.current_stage: str | None = None
        self.progress_state: dict[str, tuple[float, float | None]] = {}
        self.video_root = configured_video_root()
        self.input_var = tk.StringVar()
        self.code_var = tk.StringVar()
        self.preview_var = tk.StringVar(value=str(self.video_root / "abc-123"))
        self.status_var = tk.StringVar(value="选择视频并填写番号，然后开始。")
        self.logs_visible = tk.BooleanVar(value=False)
        self.upload_var = tk.BooleanVar(value=configured_publish_default())
        self._build_ui()
        self.code_var.trace_add("write", self._update_preview)
        self.poll_id = root.after(EVENT_POLL_MS, self._drain_events)

    def _build_ui(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("TLabel", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=(10, 5))
        style.configure("TEntry", font=("Microsoft YaHei UI", 10), padding=5)
        style.configure("Canvas.TFrame", background="#f3f5f8")
        style.configure("Card.TFrame", background="white")
        style.configure("Card.TCheckbutton", background="white", font=("Microsoft YaHei UI", 10))
        style.configure("Card.TLabel", background="white", foreground="#263244")
        style.configure("Muted.TLabel", background="white", foreground="#68758a")
        style.configure("Title.TLabel", background="#f3f5f8", font=("Microsoft YaHei UI", 20, "bold"))
        style.configure("Pending.TLabel", background="white", foreground="#8993a3")
        style.configure("Active.TLabel", background="white", foreground="#206ad5", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Done.TLabel", background="white", foreground="#208553")
        style.configure("Error.TLabel", background="white", foreground="#b84040")
        outer = ttk.Frame(self.root, style="Canvas.TFrame", padding=22)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)
        ttk.Label(outer, text="视频字幕，一次完成", style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 16))

        inputs = ttk.Frame(outer, style="Card.TFrame", padding=18)
        inputs.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        inputs.columnconfigure(1, weight=1)
        ttk.Label(inputs, text="视频文件", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.input_entry = ttk.Entry(inputs, textvariable=self.input_var)
        self.input_entry.grid(row=0, column=1, sticky="ew")
        self.browse_button = ttk.Button(inputs, text="浏览…", command=self._browse)
        self.browse_button.grid(row=0, column=2, padx=(10, 0))
        ttk.Label(inputs, text="番号", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(14, 0))
        self.code_entry = ttk.Entry(inputs, textvariable=self.code_var, width=20)
        self.code_entry.grid(row=1, column=1, sticky="w", pady=(14, 0))
        ttk.Label(inputs, text="自动规范为小写 abc-123，例如 ABC123", style="Muted.TLabel").grid(row=2, column=1, sticky="w", pady=(5, 0))
        ttk.Label(inputs, text="选中视频将移动到下方番号目录；已在该目录则原地复用。", style="Muted.TLabel", wraplength=640).grid(row=3, column=1, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(inputs, text="归档目录", style="Card.TLabel").grid(row=4, column=0, sticky="nw", pady=(10, 0))
        ttk.Label(inputs, textvariable=self.preview_var, style="Muted.TLabel", wraplength=640).grid(row=4, column=1, columnspan=2, sticky="w", pady=(10, 0))
        self.upload_checkbox = ttk.Checkbutton(inputs, text="上传到 GitHub", variable=self.upload_var,
                                               style="Card.TCheckbutton")
        self.upload_checkbox.grid(row=5, column=1, sticky="w", pady=(14, 0))
        ttk.Label(inputs, text="勾选：上传字幕到私有仓库；未勾选：只生成本地结果。", style="Muted.TLabel", wraplength=640).grid(row=6, column=1, columnspan=2, sticky="w", pady=(5, 0))

        progress = ttk.Frame(outer, style="Card.TFrame", padding=18)
        progress.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        progress.columnconfigure(0, weight=1)
        steps = ttk.Frame(progress, style="Card.TFrame")
        steps.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        self.stage_labels = {}
        for index, stage in enumerate(STAGES):
            steps.columnconfigure(index, weight=1)
            label = ttk.Label(steps, text=f"{index + 1}  {STAGE_NAMES[stage]}", style="Pending.TLabel")
            label.grid(row=0, column=index, sticky="w")
            self.stage_labels[stage] = label
        self.progress_bars = {}
        self.progress_labels = {}
        for row, stage in enumerate(("recognition", "translation"), start=1):
            line = ttk.Frame(progress, style="Card.TFrame")
            line.grid(row=row, column=0, sticky="ew", pady=(0, 15))
            line.columnconfigure(0, weight=1)
            ttk.Label(line, text=STAGE_NAMES[stage], style="Card.TLabel").grid(row=0, column=0, sticky="w")
            label = ttk.Label(line, text="等待开始", style="Muted.TLabel")
            label.grid(row=0, column=1, sticky="e")
            bar = ttk.Progressbar(line, maximum=100, mode="determinate")
            bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(7, 0))
            self.progress_labels[stage] = label
            self.progress_bars[stage] = bar
        ttk.Label(progress, textvariable=self.status_var, style="Card.TLabel", wraplength=780).grid(row=3, column=0, sticky="w", pady=(0, 3))
        ttk.Label(progress, text="全部成功后清理中间文件；最终保留视频、原文字幕和中文字幕。失败或取消时保留已有结果。", style="Muted.TLabel", wraplength=780).grid(row=4, column=0, sticky="w")

        self.log_container = ttk.Frame(outer, style="Canvas.TFrame")
        self.log_container.grid(row=3, column=0, sticky="nsew")
        self.log_container.columnconfigure(0, weight=1)
        self.log_container.rowconfigure(1, weight=1)
        ttk.Checkbutton(self.log_container, text="显示运行日志", variable=self.logs_visible, command=self._toggle_logs).grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.log_frame = ttk.Frame(self.log_container)
        self.log_frame.grid(row=1, column=0, sticky="nsew")
        self.log_frame.columnconfigure(0, weight=1)
        self.log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(self.log_frame, height=7, wrap="word", state="disabled", font=("Microsoft YaHei UI", 9), background="white", relief="flat", padx=10, pady=8)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_frame.grid_remove()
        buttons = ttk.Frame(outer, style="Canvas.TFrame")
        buttons.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        buttons.columnconfigure(0, weight=1)
        self.open_button = ttk.Button(buttons, text="打开输出目录", command=self._open_folder)
        self.open_button.grid(row=0, column=0, sticky="w")
        self.cancel_button = ttk.Button(buttons, text="取消", command=self._request_cancel, state="disabled")
        self.cancel_button.grid(row=0, column=1, padx=(0, 10))
        self.start_button = ttk.Button(buttons, text="开始处理", command=self._start)
        self.start_button.grid(row=0, column=2)

    def _browse(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择本地视频或音频", filetypes=[
            ("视频、音频和下载文件", "*.mp4 *.mkv *.webm *.mov *.avi *.ts *.m2ts *.mts *.mpeg *.mpg *.m4v *.m4a *.mp3 *.wav *.flac *.aac *.ogg *.jpeg *.jpg *.png *.bin"),
            ("所有文件", "*.*")])
        if path:
            self.input_var.set(path)

    def _update_preview(self, *_):
        try:
            code = normalize_code(self.code_var.get())
        except ValueError:
            code = "abc-123"
            if not self.running:
                self.job_dir = None
        else:
            if not self.running:
                self.job_dir = self.video_root / code
        self.preview_var.set(str(self.video_root / code))

    def _toggle_logs(self):
        if self.logs_visible.get():
            self.log_frame.grid()
        else:
            self.log_frame.grid_remove()

    def _log(self, value: object):
        text = safe_message(value).strip()
        if not text:
            return
        # Recognizer transcript lines are not useful GUI logs and must remain hidden.
        if re.match(r"^\[?\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3}\s*(?:-->|→)", text):
            return
        if any(marker in text.lower() for marker in ('"messages":', '"authorization":', '"api_key":')):
            return
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        if int(self.log_text.index("end-1c").split(".")[0]) > 1500:
            self.log_text.delete("1.0", "200.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_running(self, running: bool):
        self.running = running
        for widget in (self.input_entry, self.code_entry, self.browse_button, self.upload_checkbox, self.start_button):
            widget.configure(state="disabled" if running else "normal")
        self.cancel_button.configure(state="normal" if running and not self.cancel_requested else "disabled")

    def _start(self):
        if self.running:
            return
        try:
            source = Path(self.input_var.get().strip()).expanduser().resolve()
            if not source.is_file():
                raise ValueError("请先选择一个存在的本地视频或音频文件。")
            code = normalize_code(self.code_var.get())
            if not (BASE / "pipeline.py").is_file():
                raise ValueError("工具目录缺少 pipeline.py。")
            cancel_directory = BASE / ".work" / "gui"
            cancel_directory.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as error:
            messagebox.showerror("无法开始", safe_message(str(error)), parent=self.root)
            return
        self.code_var.set(code)
        self.video_root = configured_video_root()
        self.job_dir = self.video_root / code
        self.preview_var.set(str(self.job_dir))
        self.task_id = uuid.uuid4().hex
        self.cancel_file = cancel_directory / f"{self.task_id}.cancel"
        self.cancel_requested = False
        self.close_when_idle = False
        self.error_message = ""
        self.complete_message = ""
        self.skipped_stages.clear()
        self.reader_failed = False
        self.current_stage = None
        self.progress_state.clear()
        self.process = None
        for stage, label in self.stage_labels.items():
            label.configure(text=f"{STAGES.index(stage) + 1}  {STAGE_NAMES[stage]}", style="Pending.TLabel")
        for stage, bar in self.progress_bars.items():
            bar.stop()
            bar.configure(mode="determinate", value=0)
            self.progress_labels[stage].configure(text="等待开始")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self.status_var.set("正在启动流水线…")
        publish = bool(self.upload_var.get())
        self.skipped_stages = set() if publish else {"upload"}
        self._set_running(True)
        command = [str(python_executable()), "-u", str(BASE / "pipeline.py"), "--input", str(source),
                   "--code", code, "--events", "--allow-external-input", "--cancel-file", str(self.cancel_file),
                   "--publish" if publish else "--no-publish"]
        threading.Thread(target=self._run_pipeline, args=(command, self.cancel_file, self.task_id), daemon=True).start()

    def _run_pipeline(self, command: list[str], cancel_file: Path, task_id: str):
        process = None
        try:
            environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            process = subprocess.Popen(command, cwd=BASE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                errors="replace", bufsize=1, shell=False, env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            self.events.put(("started", process))
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip("\r\n")
                if EVENT_PREFIX in line:
                    try:
                        event = json.loads(line.partition(EVENT_PREFIX)[2])
                        if not isinstance(event, dict):
                            raise ValueError("Event must be an object")
                    except (ValueError, TypeError, RecursionError):
                        self.events.put(("log", "收到无法解析的进度事件，继续等待流水线。"))
                    else:
                        self.events.put(("event", event))
                else:
                    self.events.put(("log", line))
            process.stdout.close()
            return_code = process.wait()
        except (OSError, ValueError) as error:
            if process is None:
                self.events.put(("event", {"type": "error", "message": f"无法运行流水线：{safe_message(str(error))}"}))
                return_code = 1
            else:
                cancelled = False
                if process.poll() is None:
                    try:
                        write_cancel_marker(cancel_file, task_id)
                        cancelled = True
                    except OSError:
                        pass
                message = ("无法读取流水线进度，已请求安全停止；等待当前请求返回。" if cancelled else
                           "无法读取流水线进度，正在等待流水线退出。")
                self.events.put(("reader_error", {"message": message, "cancel_requested": cancelled}))
                if process.stdout is not None:
                    drain_pipe(process.stdout)
                # The reader has been drained or closed before waiting; no hard kill.
                return_code = process.wait()
        self.events.put(("exit", return_code))

    def _drain_events(self):
        self.poll_id = None
        if self.closing:
            return
        for _ in range(300):
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "started":
                self.process = payload
            elif kind == "log":
                self._log(payload)
            elif kind == "event":
                self._handle_event(payload)
            elif kind == "reader_error":
                self.reader_failed = True
                if payload.get("cancel_requested"):
                    self.cancel_requested = True
                    self.cancel_button.configure(state="disabled")
                self._handle_event({"type": "error", "message": payload.get("message")})
            elif kind == "exit":
                self._finish(int(payload))
        if not self.closing:
            self.poll_id = self.root.after(EVENT_POLL_MS, self._drain_events)

    def _handle_event(self, event: dict):
        kind = event.get("type")
        message = safe_message(event.get("message", ""))
        if kind == "stage":
            stage = event.get("stage")
            if not isinstance(stage, str) or stage not in STAGES:
                return
            self.current_stage = stage
            if stage == "complete":
                self.complete_message = message
                skipped = event.get("skipped", [])
                self.skipped_stages = {item for item in skipped
                    if isinstance(item, str) and item in STAGES and item != "complete"} if isinstance(skipped, list) else set()
            index = STAGES.index(stage)
            for other, label in self.stage_labels.items():
                other_index = STAGES.index(other)
                skipped = other in self.skipped_stages
                label.configure(text=f"{other_index + 1}  {STAGE_NAMES[other]}" + ("（跳过）" if skipped else ""),
                    style="Pending.TLabel" if skipped else "Done.TLabel" if other_index < index else
                          "Active.TLabel" if other_index == index else "Pending.TLabel")
            for tracked, bar in self.progress_bars.items():
                if tracked in self.skipped_stages:
                    bar.stop()
                    bar.configure(mode="determinate", value=0)
                    self.progress_labels[tracked].configure(text="跳过")
                elif STAGES.index(tracked) < index:
                    bar.stop()
                    bar.configure(mode="determinate", value=100)
                    self.progress_labels[tracked].configure(text="已完成")
                elif tracked == stage:
                    bar.stop()
                    bar.configure(mode="indeterminate", value=0)
                    bar.start(20)
                    self.progress_labels[tracked].configure(text="处理中，等待进度…")
            if isinstance(event.get("job_dir"), str) and event["job_dir"]:
                self.job_dir = Path(event["job_dir"])
                self.preview_var.set(str(self.job_dir))
            local_input = event.get("local_input")
            if stage in {"organize", "recognition"} and isinstance(local_input, str) and local_input.strip() and "\x00" not in local_input:
                actual_input = Path(local_input)
                if self.job_dir is not None and actual_input.parent == self.job_dir:
                    self.input_var.set(str(actual_input))
            if message:
                self._log(message)
            if not self.cancel_requested:
                self.status_var.set(message or f"正在{STAGE_NAMES[stage]}…")
        elif kind == "progress":
            stage = event.get("stage")
            if not isinstance(stage, str) or stage not in self.progress_bars:
                return
            if stage in self.skipped_stages:
                return
            current, total = event.get("current"), event.get("total")
            bar, label = self.progress_bars[stage], self.progress_labels[stage]
            if valid_number(current) and valid_number(total) and total > 0:
                bar.stop()
                percent = min(100.0, current / total * 100)
                bar.configure(mode="determinate", value=percent)
                if stage == "translation":
                    label.configure(text=f"{int(current)} / {int(total)} 条  ·  {percent:.1f}%")
                else:
                    label.configure(text=f"{elapsed_text(current)} / {elapsed_text(total)}  ·  {percent:.1f}%")
                self.progress_state[stage] = (current, total)
            else:
                if str(bar.cget("mode")) != "indeterminate":
                    bar.stop()
                    bar.configure(mode="indeterminate", value=0)
                    bar.start(20)
                if valid_number(current):
                    label.configure(text=f"已完成 {int(current)} 条" if stage == "translation" else f"已识别 {elapsed_text(current)}")
                else:
                    label.configure(text="处理中，等待进度…")
            if message and not self.cancel_requested:
                self.status_var.set(message)
        elif kind == "notice":
            if event.get("stage") == self.current_stage and message:
                self._log(message)
                if not self.cancel_requested:
                    self.status_var.set(message)
        elif kind == "error":
            self.error_message = message or "流水线已停止，请查看日志。"
            self.status_var.set(self.error_message)
            if self.current_stage in self.stage_labels:
                self.stage_labels[self.current_stage].configure(style="Error.TLabel")
            self._log(self.error_message)

    def _request_cancel(self):
        if not self.running or self.cancel_requested:
            return
        try:
            if self.cancel_file is None or self.task_id is None:
                raise OSError("当前任务缺少取消标记路径。")
            write_cancel_marker(self.cancel_file, self.task_id)
        except OSError as error:
            messagebox.showerror("无法请求取消", safe_message(str(error)) + "\n任务仍在运行，请等待结束。", parent=self.root)
            return
        self.cancel_requested = True
        self.cancel_button.configure(state="disabled")
        self.status_var.set("正在安全停止当前任务；已完成的结果会保留。")
        self._log("已请求取消，等待流水线保存已有结果并退出。")

    def _remove_cancel_file(self):
        if self.cancel_file is None or self.task_id is None:
            return
        try:
            expected_parent = (BASE / ".work" / "gui").resolve()
            if self.cancel_file.parent.resolve() == expected_parent and self.cancel_file.name == f"{self.task_id}.cancel":
                self.cancel_file.unlink(missing_ok=True)
        except OSError:
            self._log("任务已退出，取消标记暂未删除；不影响新任务。")
        self.cancel_file = None
        self.task_id = None

    def _finish(self, return_code: int):
        for bar in self.progress_bars.values():
            bar.stop()
        self.process = None
        self._remove_cancel_file()
        if return_code == 0:
            self.status_var.set(self.complete_message or (
                "进度读取中断，流水线已成功退出；请查看结果目录。" if self.reader_failed else
                "流水线已成功退出；请查看结果目录。"))
            if self.complete_message:
                for stage, label in self.stage_labels.items():
                    label.configure(style="Pending.TLabel" if stage in self.skipped_stages else "Done.TLabel")
        elif self.reader_failed:
            self.status_var.set("流水线进度读取中断，任务已退出；请查看目录中的已有结果。")
        elif self.cancel_requested or return_code == 130:
            self.status_var.set("任务已取消，已有结果保留；可以重新开始继续处理。")
        else:
            self.status_var.set(self.error_message or f"任务已停止（退出码 {return_code}），请查看日志。")
        self._set_running(False)
        if self.close_when_idle:
            self.root.after_idle(self._destroy)

    def _open_folder(self):
        folder = self.job_dir
        if folder is None:
            try:
                folder = self.video_root / normalize_code(self.code_var.get())
            except ValueError:
                folder = self.video_root
        if not folder.is_dir():
            folder = self.video_root
        try:
            os.startfile(str(folder))
        except OSError as error:
            messagebox.showerror("无法打开目录", safe_message(str(error)), parent=self.root)

    def _close(self):
        if not self.running:
            self._destroy()
            return
        if self.cancel_requested:
            self.close_when_idle = True
            self.status_var.set("正在安全停止，流水线退出后窗口自动关闭。")
            return
        if messagebox.askyesno("任务仍在运行", "是否取消当前任务并在安全停止后关闭窗口？\n若翻译请求已发送，需要等待当前请求返回。", parent=self.root):
            self.close_when_idle = True
            self._request_cancel()

    def _destroy(self):
        if self.closing or self.running:
            return
        self.closing = True
        if self.poll_id is not None:
            try:
                self.root.after_cancel(self.poll_id)
            except tk.TclError:
                pass
            self.poll_id = None
        self.root.destroy()


def main():
    root = tk.Tk()
    SubtitleApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
