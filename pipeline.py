"""Local media -> original SRT -> translated SRT -> private GitHub archive."""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import uuid

from github_archive import publish_subtitles
from job_control import check_cancel, configure as configure_events, emit, progress, stage
from media_move import transfer_video
from recognition_runner import run_recognition
from subtitle_io import DeepSeekTranslator, TranslationError, load_srt, render_srt, write_srt

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

BASE = Path(__file__).resolve().parent
MEDIA_EXTENSIONS = {'.mp4', '.mkv', '.webm', '.mov', '.avi', '.ts', '.m2ts', '.mts',
                    '.mpeg', '.mpg', '.m4v', '.m4a', '.mp3', '.wav', '.aac', '.flac', '.ogg'}
DEFAULTS = {
    'video_root': r'D:\Videos\cat-catch',
    'engine': r'D:\PotPlayer\Engine\Faster-Whisper-XXL\faster-whisper-xxl.exe',
    'model': r'D:\PotPlayer\Model\faster-whisper-large-v3-turbo',
    'language': 'auto', 'source_language': 'auto',
    'target_language': 'Simplified Chinese', 'deepseek_model': 'deepseek-flash',
    'api_key_file': 'deepseek_api_key.txt', 'github_repo': 'Hel10o/media-library', 'publish': True,
}
FINAL_FILES = ('original.srt', 'zh-CN.srt', 'bilingual.srt', 'manifest.json')
GENERATED_SUBTITLES = {'original.srt', 'zh-cn.srt', 'bilingual.srt'}


def detect_media_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in MEDIA_EXTENSIONS:
        return suffix.lstrip('.')
    if suffix not in {'.jpg', '.jpeg', '.png', '.bin'}:
        return None
    # Some downloaded media is given an image extension. Inspect container headers
    # only; do not decode images or video, or read any subtitle text here.
    with path.open('rb') as handle:
        head = handle.read(4096)
    if len(head) >= 377 and head[0] == head[188] == head[376] == 0x47:
        return 'ts'
    if len(head) >= 389 and head[4] == head[196] == head[388] == 0x47:
        return 'm2ts'
    if len(head) >= 12 and head[4:8] in {b'ftyp', b'styp'}:
        return 'mp4'
    if head.startswith(bytes.fromhex('1a45dfa3')):
        return 'webm'
    if head.startswith(b'RIFF') and head[8:12] == b'WAVE':
        return 'wav'
    if head.startswith(b'RIFF') and head[8:12] == b'AVI ':
        return 'avi'
    return None


def is_source_subtitle(path: Path) -> bool:
    return (path.suffix.lower() == '.srt' and path.name.lower() not in GENERATED_SUBTITLES
            and not re.search(r'(?:^|[._ -])(?:zh(?:[-_](?:cn|tw|hans|hant))?|chs|cht|cn|bilingual|translated)\.srt$',
                              path.name, re.I))


def normalize_code(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError('番号必须是文字。')
    compact = re.sub(r'\s+', '', value.strip().lower()).replace('_', '-')
    match = re.fullmatch(r'([a-z]+)-?([0-9]+)', compact)
    if not match or len(compact) > 63:
        raise ValueError('番号格式为英文字母加数字，例如 ABC123、ABC_123 或 abc-123。')
    return f'{match[1]}-{match[2]}'


def infer_code(path: Path, video_root: Path, explicit: str | None = None) -> str:
    if explicit:
        return normalize_code(explicit)
    path, video_root = path.resolve(), video_root.resolve()
    if path.is_relative_to(video_root):
        relative = path.relative_to(video_root)
        if len(relative.parts) >= 2 and not relative.parts[0].startswith('.'):
            return normalize_code(relative.parts[0])
    # Only infer an identifier already present in the user's filename/directory.
    # This function does not search any website or identify content.
    pattern = r'(?<![A-Za-z0-9])([A-Za-z]{2,20}(?:-[A-Za-z0-9]{1,16})*-\d{2,12})(?![A-Za-z0-9])'
    for value in (path.stem, path.parent.name):
        matches = {normalize_code(item) for item in re.findall(pattern, value)}
        if len(matches) == 1:
            return matches.pop()
        if len(matches) > 1:
            raise ValueError('文件名含多个番号，请通过 --code 明确指定一个。')
    raise ValueError('无法从文件名或所在文件夹识别番号，请通过 --code 指定。')


def read_settings() -> dict:
    settings = dict(DEFAULTS)
    local = BASE / 'config.local.json'
    if local.exists():
        data = json.loads(local.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict):
            raise ValueError('config.local.json 必须是 JSON 对象。')
        if any(k in data for k in ('api_key', 'cookie', 'token', 'password')):
            raise ValueError('请将 DeepSeek 密钥单独放在工具目录的 deepseek_api_key.txt 中。')
        settings.update(data)
    settings['deepseek_model'] = 'deepseek-flash'
    if not isinstance(settings['publish'], bool):
        raise ValueError('publish 必须是 true 或 false。')
    for name in ('language', 'source_language'):
        value = settings[name]
        if is_auto_language(value):
            settings[name] = 'auto'
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} 必须是 auto 或语言名称/代码。')
        else:
            settings[name] = value.strip()
    return settings


def is_auto_language(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip().casefold() in
                             {'', 'auto', 'none', '自动', '自动检测', '自动识别'})


def read_api_key(settings: dict) -> str:
    name = settings.get('api_key_file', 'deepseek_api_key.txt')
    if not isinstance(name, str) or not name.strip():
        raise ValueError('api_key_file 必须是工具目录内的密钥文件名。')
    path = (BASE / name).resolve()
    if not path.is_relative_to(BASE.resolve()) or path == BASE.resolve():
        raise ValueError('密钥文件必须位于工具本地目录内。')
    if not path.is_file():
        raise RuntimeError(f'请先在此文件中填写 DeepSeek API Key：{path}')
    if path.stat().st_size > 16384:
        raise ValueError('密钥文件只需要填写一行 API Key。')
    key = path.read_text(encoding='utf-8-sig').strip()
    if not key or any(ch.isspace() or ord(ch) < 33 or ord(ch) > 126 for ch in key):
        raise ValueError(f'请在此文件中只填写一行 DeepSeek API Key：{path}')
    return key


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.state-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            check_cancel()
            result.update(block)
    return result.hexdigest()


def fingerprint(path: Path, settings: dict, *, content_hash: str | None = None) -> str:
    if content_hash is None:
        content_hash = hashlib.sha256(render_srt(load_srt(path)).encode('utf-8')).hexdigest() \
            if path.suffix.lower() == '.srt' else file_hash(path)
    spec = {
        'sha256': content_hash, 'language': settings['language'],
        'model': settings['model'], 'source_language': settings['source_language'],
        'target_language': settings['target_language'], 'deepseek_model': settings['deepseek_model'],
        'pipeline_version': 1,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def existing_job_directory(root: Path, code: str) -> Path:
    matches = [p for p in root.iterdir() if p.name.casefold() == code] if root.is_dir() else []
    if len(matches) > 1:
        raise ValueError('该番号存在多个大小写不同的目录，请先整理。')
    job = matches[0] if matches else root / code
    resolved = job.resolve()
    if not resolved.is_relative_to(root) or resolved == root or (job.exists() and not job.is_dir()):
        raise ValueError('番号目录必须是视频根目录内的单层文件夹。')
    return job


def ensure_lowercase_directory(root: Path, job: Path, code: str) -> Path:
    desired = root / code
    if not desired.resolve().is_relative_to(root) or desired.resolve() == root:
        raise ValueError('番号目录超出视频根目录，已停止。')
    if job.exists() and job.name != code:
        # Windows can treat case-only paths as identical; use a checked temporary name.
        temporary = root / ('.rename-' + uuid.uuid4().hex)
        if not job.resolve().is_relative_to(root) or not temporary.resolve().is_relative_to(root):
            raise ValueError('目录重命名目标超出视频根目录。')
        os.rename(job, temporary)
        try:
            os.rename(temporary, desired)
        except OSError:
            os.rename(temporary, job)
            raise
    else:
        desired.mkdir(parents=True, exist_ok=True)
    return desired


def move_without_copy(source: Path, target: Path, root: Path, job: Path, *,
                      allow_external: bool = False, expected_hash: str | None = None) -> None:
    source, target = source.resolve(), target.absolute()
    if (source.parent not in {root, job.resolve()} and not allow_external) \
            or not target.resolve().is_relative_to(job.resolve()):
        raise ValueError('只能将根目录或该番号目录中的文件移动到当前番号目录。')
    if source == target.resolve():
        if source.name != target.name:
            temporary = job / ('.rename-' + uuid.uuid4().hex + source.suffix)
            if not temporary.resolve().is_relative_to(job.resolve()):
                raise ValueError('视频重命名目标超出番号目录。')
            os.rename(source, temporary)
            try:
                os.rename(temporary, target)
            except OSError:
                os.rename(temporary, source)
                raise
        return
    if target.exists():
        if not target.is_file() or not os.path.samefile(source, target):
            raise ValueError(f'目标已有同名文件，不能覆盖：{target.name}')
        source.unlink()  # Only remove a redundant name for this same physical file.
        return
    try:
        check_cancel()
        os.rename(source, target)
    except OSError as error:
        if allow_external and expected_hash and (error.errno == errno.EXDEV or getattr(error, 'winerror', None) == 17):
            print('正在跨盘移动视频，完成后原位置不保留副本。', flush=True)
            transfer_video(source, target, expected_hash, cancel_check=check_cancel)
            return
        raise RuntimeError('移动文件失败；程序不会退回复制，请检查文件是否被占用及目录权限。') from error


def completion_record_path(code: str) -> Path:
    record = BASE / '.work' / 'completed' / f'{normalize_code(code)}.json'
    if not record.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('完成记录必须位于工具目录内。')
    return record


def is_reparse_path(path: Path) -> bool:
    attributes = getattr(path.lstat(), 'st_file_attributes', 0)
    return path.is_symlink() or bool(attributes & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400))


def prepare_job(path: Path, settings: dict, code: str, *, allow_external: bool = False) -> tuple[Path, Path, str]:
    root = Path(settings['video_root']).resolve()
    code = normalize_code(code)
    path = path.resolve()
    job = existing_job_directory(root, code)
    old_job = job.resolve()
    if path.is_relative_to(BASE.resolve()):
        raise ValueError('请选择工具目录之外的本地视频。')
    if path.parent not in {root, old_job} and not allow_external:
        raise ValueError('请把视频放在 cat-catch 根目录，或当前番号目录中。')
    content_hash = file_hash(path)
    job_id = fingerprint(path, settings, content_hash=content_hash)
    requested_id = job_id
    marker = job / '.work' / 'task.json'
    if not marker.resolve().is_relative_to(old_job):
        raise ValueError('任务记录目录超出当前番号目录。')
    completed = completion_record_path(code)
    state_path = marker
    if not marker.exists() and completed.exists():
        state_path = completed
    saved = None
    if state_path.exists():
        saved = json.loads(state_path.read_text(encoding='utf-8'))
        if state_path == completed and (not isinstance(saved, dict) or saved.get('completed') is not True
                                        or saved.get('video_root') != str(root)):
            raise ValueError('该番号的完成记录无效或属于其他视频根目录，不能复用。')
        saved_id = saved.get('job_id') if isinstance(saved, dict) else None
        if not isinstance(saved_id, str) or not re.fullmatch(r'[0-9a-f]{16}', saved_id):
            raise ValueError('该番号的任务记录无效，不能配给当前视频。')
        prior_requested_id = saved.get('requested_fingerprint')
        if prior_requested_id is not None:
            compatible = prior_requested_id == requested_id
        else:
            compatible = saved_id == requested_id
            if not compatible and is_auto_language(settings['language']) and is_auto_language(settings['source_language']):
                legacy_settings = dict(settings, language='ja', source_language='Japanese')
                compatible = saved_id == fingerprint(path, legacy_settings, content_hash=content_hash)
        if not compatible:
            raise ValueError('该番号目录已有不同视频或配置的任务，不能覆盖；请换一个标识或先整理已有结果。')
        # Keep the old work directory while separately binding the current request.
        job_id = saved_id
    elif any((job / name).exists() for name in FINAL_FILES):
        raise ValueError('该番号目录已有未关联的字幕结果，不能配给新视频。')
    media_format = detect_media_format(path)
    if media_format is None:
        raise ValueError('请选择支持的视频文件。')
    if job.is_dir():
        for existing in job.iterdir():
            if existing.is_file() and detect_media_format(existing) is not None and not os.path.samefile(path, existing):
                raise ValueError('该番号目录已有另一个视频，不能移动新视频进去。')
    input_name = f'{code}.{media_format}'
    local_input = job / input_name
    companions = [p for p in path.parent.iterdir() if p.is_file() and p != path
                  and p.suffix.lower() in {'.srt', '.ass', '.ssa', '.vtt'}
                  and p.name.casefold().startswith(path.stem.casefold() + '.')] if path.parent in {root, old_job} else []
    for source, target in [(path, local_input)] + [(p, job / p.name) for p in companions]:
        if (source.resolve().parent not in {root, old_job} and not (allow_external and source == path)) \
                or not target.resolve().is_relative_to(old_job):
            raise ValueError('视频和相关字幕必须位于根目录或当前番号目录内。')
        if target.exists() and source.resolve() != target.resolve() and not os.path.samefile(source, target):
            raise ValueError(f'目标已有同名文件，不能覆盖：{target.name}')
    relative_source = path.relative_to(old_job) if path.parent == old_job else None
    job = ensure_lowercase_directory(root, job, code)
    if relative_source is not None:
        path = job / relative_source
        companions = [job / p.name for p in companions]
    local_input = job / input_name
    move_without_copy(path, local_input, root, job, allow_external=allow_external, expected_hash=content_hash)
    for source in companions:
        move_without_copy(source, job / source.name, root, job)
    marker = job / '.work' / 'task.json'
    atomic_json(marker, {'code': code, 'job_id': job_id, 'local_input': local_input.name,
                         'input_sha256': content_hash, 'requested_language': settings['language'],
                         'requested_fingerprint': requested_id,
                         'source_language': settings['source_language']})
    # Earlier versions also kept a second top-level name for the same video.
    # Only unlink such aliases after the selected canonical video is in place.
    for alias in job.iterdir():
        if alias.is_file() and alias.resolve() != local_input.resolve() and detect_media_format(alias) is not None:
            if os.path.samefile(alias, local_input):
                alias.unlink()
    return job, local_input, job_id


def collect_inputs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError('输入路径不存在。')
    folders = [path] + sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith('.'))
    result, seen = [], set()
    for folder in folders:
        files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith('.'))
        media = [p for p in files if detect_media_format(p) is not None]
        # Sidecar subtitles are not new tasks when the same folder has media.
        sources = media or [p for p in files if is_source_subtitle(p)]
        for source in sources:
            stat = source.stat()
            identity = (stat.st_dev, stat.st_ino) if stat.st_ino else str(source.resolve())
            if identity not in seen:
                seen.add(identity)
                result.append(source)
    return result


def preflight_inputs(path: Path, settings: dict, explicit_code: str | None = None) -> dict:
    path = path.resolve()
    root = Path(settings['video_root']).resolve()
    if explicit_code:
        code = normalize_code(explicit_code)
        folder = path
        if folder == root:
            root_files = sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith('.')) if root.is_dir() else []
            files = [p for p in root_files if detect_media_format(p) is not None]
            if not files:
                folder = existing_job_directory(root, code)
                files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')
                               and detect_media_format(p) is not None) if folder.is_dir() else []
        elif path.is_file():
            files = [path] if detect_media_format(path) is not None else []
        else:
            files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')
                           and detect_media_format(p) is not None) if folder.is_dir() else []
    else:
        files = collect_inputs(path)
    if not files:
        raise ValueError('目录里没有可处理的媒体文件或原文 SRT。')
    grouped, seen = {}, set()
    for source in files:
        stat = source.stat()
        identity = (stat.st_dev, stat.st_ino) if stat.st_ino else str(source.resolve())
        if identity in seen:
            continue
        seen.add(identity)
        media_format = detect_media_format(source)
        if source.suffix.lower() != '.srt' and media_format is None:
            raise ValueError('输入不是支持的媒体文件或 SRT 字幕。')
        code = infer_code(source, Path(settings['video_root']), explicit_code)
        group = grouped.setdefault(code, {'code': code, 'inputs': []})
        group['inputs'].append({
            'path': str(source.resolve()), 'name': source.name,
            'format': media_format or 'srt', 'kind': 'media' if media_format else 'subtitle',
            'size_bytes': stat.st_size,
        })
    return {'groups': list(grouped.values())}


def load_selection(path: Path) -> list[tuple[Path, str]]:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('选择列表超过大小限制。')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, list) or len(data) != 1:
        raise ValueError('选择列表必须且仅包含一个视频任务。')
    tasks, codes = [], set()
    for item in data:
        if not isinstance(item, dict) or set(item) != {'path', 'code'} or not isinstance(item['path'], str):
            raise ValueError('选择列表格式无效。')
        code = normalize_code(item['code'])
        source = Path(item['path']).resolve()
        if not source.is_file() or detect_media_format(source) is None:
            raise ValueError('选择列表中的输入文件不存在或类型不受支持。')
        if code in codes:
            raise ValueError('每个番号只能选择一个输入文件。')
        codes.add(code)
        tasks.append((source, code))
    return tasks


def doctor(settings: dict) -> int:
    checks = {
        'Python': sys.version.split()[0],
        '默认视频根目录': settings['video_root'],
        '识别引擎': Path(settings['engine']).is_file(),
        '模型文件': (Path(settings['model']) / 'model.bin').is_file(),
        'DeepSeek Key 本地文件': settings.get('api_key_file', 'deepseek_api_key.txt'),
        'Git': bool(shutil.which('git')), 'GitHub CLI': bool(shutil.which('gh')),
        '私有仓库配置': settings.get('github_repo') or '尚未配置',
        '翻译后自动上传': settings['publish'],
    }
    for key, value in checks.items():
        print(f'{key}: {value}')
    return 0


def completed_recognition(attempt: Path, source: Path) -> list | None:
    """Require the engine's final output and completion lines for this exact input."""
    generated, log = attempt / (source.stem + '.srt'), attempt / 'recognition.log'
    if not generated.is_file() or not log.is_file():
        return None
    if generated.stat().st_mtime_ns > log.stat().st_mtime_ns:
        return None
    document = log.read_text(encoding='utf-8', errors='replace')
    start = re.search(r'^Starting to process:\s*(.+?)\s*$', document, re.M)
    written = re.search(r"^Subtitles are written to ['\"](.+?)['\"] directory\.\s*$", document, re.M)
    finished = re.search(r'^Operation finished in:[ \t]*\S[^\r\n]*$', document, re.M)
    if not start or not written or not finished or not start.start() < written.start() < finished.start():
        return None
    if Path(start[1]).resolve() != source.resolve() or Path(written[1]).resolve() != attempt.resolve():
        return None
    try:
        return load_srt(generated)
    except (OSError, ValueError):
        return None


def save_recognition(cues: list, attempt: Path, target: Path, work: Path,
                     *, exit_code: int | None, recovered: bool, source: Path | None = None) -> None:
    generated = attempt / ((source.stem if source is not None else 'input') + '.srt')
    write_srt(target, cues, source_path=generated)
    state = {
        'status': 'complete_with_exit_error' if exit_code else 'complete',
        'engine_exit_code': exit_code, 'recovered_from_work': recovered,
        'cue_count': len(cues), 'last_end_ms': max(c.end_ms for c in cues),
        'attempt': str(attempt.relative_to(work)) or '.',
    }
    atomic_json(work / 'recognition.json', state)


def remove_legacy_video_links(media: Path, work: Path) -> None:
    """Remove only known old work aliases sharing the video's actual file identity."""
    parent = work.parent.resolve()
    if not media.is_file() or not parent.is_dir():
        return
    for alias in parent.glob('*/input.*'):
        if alias.suffix.lower() not in MEDIA_EXTENSIONS or not alias.is_file():
            continue
        if not alias.resolve().is_relative_to(parent) or alias.resolve() == media.resolve():
            continue
        if os.path.samefile(alias, media):
            alias.unlink()


def transcribe(media: Path, target: Path, settings: dict, work: Path) -> None:
    check_cancel()
    if target.exists():
        load_srt(target)
        remove_legacy_video_links(media, work)
        print('复用已生成的原文字幕。')
        return
    work.mkdir(parents=True, exist_ok=True)
    source = media.resolve()
    # Old versions may have finished writing SRT before the native engine crashed
    # during shutdown. A valid partial SRT alone is never proof of completion.
    attempts = [work]
    runs = work / 'runs'
    if runs.is_dir():
        attempts += sorted((p for p in runs.iterdir() if p.is_dir()),
                           key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for previous in attempts:
        cues = completed_recognition(previous, source)
        previous_source = source
        if cues is None:
            # Recover old output before removing an old hard-link entry; never create it.
            media_format = detect_media_format(media)
            legacy_source = work / ('input.' + (media_format or media.suffix.lstrip('.').lower()))
            if legacy_source.is_file() and os.path.samefile(legacy_source, media):
                cues = completed_recognition(previous, legacy_source)
                previous_source = legacy_source
        if cues is not None:
            previous_state = previous / 'recognition.json'
            exit_code = None
            if previous_state.is_file():
                try:
                    exit_code = json.loads(previous_state.read_text(encoding='utf-8')).get('engine_exit_code')
                except (OSError, ValueError, AttributeError):
                    pass
            save_recognition(cues, previous, target, work, exit_code=exit_code, recovered=True,
                             source=previous_source)
            remove_legacy_video_links(media, work)
            print('已恢复完成的原文字幕；日志和字幕结构已核对，无需重新识别。')
            return
    engine = Path(settings['engine'])
    model = Path(settings['model'])
    if not engine.is_file() or not (model / 'model.bin').is_file():
        raise RuntimeError('识别引擎或模型不存在，请检查 config.local.json。')
    attempt = runs / uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    remove_legacy_video_links(media, work)
    model_name = model.name.removeprefix('faster-whisper-')
    args = [str(engine), str(source), '--model', model_name, '--model_dir', str(model.parent),
            '--task', 'transcribe',
            '--device', 'cuda', '--compute_type', 'float16', '--batch_size', '1',
            '--output_format', 'srt', '--output_dir', str(attempt), '--verbose', 'False', '--print_progress']
    if not is_auto_language(settings['language']):
        args += ['--language', settings['language']]
    print('正在使用 GPU 识别整个文件；无需播放视频。')
    log = attempt / 'recognition.log'
    atomic_json(attempt / 'recognition.json', {'status': 'running', 'engine_exit_code': None})
    try:
        exit_code = run_recognition(args, log, attempt,
                                    env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                                    progress=lambda current, total: progress('recognition', current, total, 'seconds'),
                                    cancel_check=check_cancel)
    except KeyboardInterrupt:
        atomic_json(attempt / 'recognition.json', {'status': 'interrupted', 'engine_exit_code': None})
        raise
    except (OSError, RuntimeError) as error:
        atomic_json(attempt / 'recognition.json', {'status': 'failed', 'engine_exit_code': None,
                                                 'error_type': type(error).__name__})
        raise RuntimeError(f'无法运行识别引擎；日志：{log}') from error
    generated = attempt / (source.stem + '.srt')
    if exit_code:
        cues = completed_recognition(attempt, source)
        if cues is None:
            atomic_json(attempt / 'recognition.json', {'status': 'failed', 'engine_exit_code': exit_code})
            code_hex = f'0x{exit_code & 0xFFFFFFFF:08X}'
            raise RuntimeError(f'识别失败（退出码 {exit_code} / {code_hex}）；日志：{log}')
        print(f'识别已完成，但引擎退出异常（0x{exit_code & 0xFFFFFFFF:08X}）；已核对并保留字幕。')
    else:
        if not generated.is_file():
            atomic_json(attempt / 'recognition.json', {'status': 'failed', 'engine_exit_code': 0})
            raise RuntimeError(f'识别引擎未生成本次字幕文件；日志：{log}')
        try:
            cues = load_srt(generated)
        except (OSError, ValueError) as error:
            atomic_json(attempt / 'recognition.json', {'status': 'failed', 'engine_exit_code': 0,
                                                     'error_type': type(error).__name__})
            raise RuntimeError(f'本次识别字幕未通过结构检查；日志：{log}') from error
    atomic_json(attempt / 'recognition.json', {
        'status': 'complete_with_exit_error' if exit_code else 'complete',
        'engine_exit_code': exit_code,
    })
    save_recognition(cues, attempt, target, work, exit_code=exit_code, recovered=False,
                     source=source)


def validate_outputs(source: Path, chinese: Path, bilingual: Path | None = None) -> int:
    original = load_srt(source)
    outputs = (chinese,) if bilingual is None else (chinese, bilingual)
    for output in outputs:
        translated = load_srt(output)
        if [(c.index, c.start_ms, c.end_ms) for c in original] != [
                (c.index, c.start_ms, c.end_ms) for c in translated]:
            raise ValueError('导出字幕的编号或时间轴发生变化，停止上传。')
    return len(original)


def cleanup_completed_job(job: Path, media: Path, settings: dict) -> None:
    """Keep three files after the caller has completed all selected task stages."""
    if is_reparse_path(job):
        raise ValueError('番号目录是链接或重解析目录，停止清理。')
    root, job, media = Path(settings['video_root']).resolve(), job.resolve(), media.resolve()
    code = normalize_code(job.name)
    if job.parent != root or BASE.resolve().is_relative_to(job) or job.name != code:
        raise ValueError('只能清理视频根目录下当前小写番号目录。')
    original, chinese = job / 'original.srt', job / 'zh-CN.srt'
    keep = {media, original, chinese}
    for path in keep:
        if path.parent != job or path.resolve() != path or not path.is_file() or is_reparse_path(path):
            raise ValueError('清理前必须有同一番号目录内的三个普通文件。')
    if len(keep) != 3 or detect_media_format(media) is None:
        raise ValueError('清理前必须确认保留一个视频及两份字幕。')
    validate_outputs(original, chinese)
    marker = job / '.work' / 'task.json'
    if not marker.resolve().is_relative_to(job) or not marker.is_file():
        raise ValueError('任务记录缺失，停止清理以便保留当前结果。')
    state = json.loads(marker.read_text(encoding='utf-8'))
    if not isinstance(state, dict) or state.get('code') != code or state.get('local_input') != media.name \
            or not isinstance(state.get('job_id'), str) or not re.fullmatch(r'[0-9a-f]{16}', state['job_id']) \
            or not isinstance(state.get('input_sha256'), str) \
            or not re.fullmatch(r'[0-9a-f]{64}', state['input_sha256']) \
            or not isinstance(state.get('requested_fingerprint'), str) \
            or not re.fullmatch(r'[0-9a-f]{16}', state['requested_fingerprint']):
        raise ValueError('任务记录与保留的视频不一致，停止清理。')

    # Inspect every descendant before the first deletion. Never follow a link or junction.
    stack = [job]
    while stack:
        directory = stack.pop()
        check_cancel()
        for entry in directory.iterdir():
            if is_reparse_path(entry) or not entry.resolve().is_relative_to(job):
                raise ValueError('番号目录包含链接或越界路径，停止清理。')
            if entry.is_dir():
                stack.append(entry)
            elif entry.is_file() and entry not in keep and detect_media_format(entry) is not None:
                if not os.path.samefile(entry, media):
                    raise ValueError('待清理内容包含另一份媒体文件，已保留全部文件。')
            elif not entry.is_file():
                raise ValueError('番号目录包含不支持的文件类型，停止清理。')
    pending = [entry for entry in job.iterdir() if entry not in keep]
    # Persist the binding outside the job before deleting its resumable working data.
    completion = {name: state[name] for name in ('code', 'job_id', 'local_input', 'input_sha256',
                                                'requested_fingerprint')}
    completion.update(completed=True, video_root=str(root),
                      original_sha256=file_hash(original), chinese_sha256=file_hash(chinese))
    atomic_json(completion_record_path(code), completion)
    try:
        for entry in pending:
            check_cancel()
            if entry.parent != job or not entry.resolve().is_relative_to(job) \
                    or is_reparse_path(entry):
                raise ValueError('清理路径在执行期间发生变化，已停止。')
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    except OSError as error:
        raise RuntimeError('字幕已生成，但部分中间文件被占用，清理未完成；重跑同一番号可继续。') from error
    if set(job.iterdir()) != keep:
        raise RuntimeError('字幕已生成，但目录内还有新增文件，重跑同一番号可继续清理。')
    print('清理完成，番号目录仅保留视频、original.srt 和 zh-CN.srt。', flush=True)


def publish(job: Path, settings: dict) -> None:
    check_cancel()
    try:
        publish_subtitles(job, settings.get('github_repo', ''), BASE, cancel_check=check_cancel)
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError(f'GitHub 上传未完成：{error} 本地字幕已保留，重跑同一番号可继续上传。') from error


def process(path: Path, settings: dict, args: argparse.Namespace) -> Path:
    path = path.resolve()
    if not path.is_file() or detect_media_format(path) is None:
        raise ValueError('输入必须是支持的本地视频文件。')
    code = infer_code(path, Path(settings['video_root']), getattr(args, 'code', None))
    api_key = '' if args.transcribe_only else read_api_key(settings)
    stages = 4 if args.publish else 3
    stage('organize', '检查视频并按番号归档。')
    print(f'阶段 1/{stages}：移动视频到 {code} 文件夹。', flush=True)
    job, path, job_id = prepare_job(path, settings, code, allow_external=getattr(args, 'allow_external_input', False))
    # Send the actual moved path even if cancellation arrived at the end of the move.
    emit('stage', stage='organize', message='视频已归档。', job_dir=str(job), local_input=str(path))
    work = job / '.work' / job_id
    original = job / 'original.srt'
    language_label = '自动检测视频语言' if is_auto_language(settings['language']) else f"语言：{settings['language']}"
    stage('recognition', f'正在识别原始字幕，{language_label}。', job_dir=job, local_input=path)
    print(f'阶段 2/{stages}：识别原文字幕（{language_label}）。', flush=True)
    transcribe(path, original, settings, work)
    cues = load_srt(original)
    print(f'原文字幕共 {len(cues)} 条。')
    if args.transcribe_only:
        print(f'原文字幕已保存：{original}')
        stage('complete', '原始字幕已保存。', job_dir=job, skipped=['translation', 'upload', 'cleanup'])
        return job
    stage('translation', '正在将原始字幕翻译为简体中文。', job_dir=job)
    progress('translation', 0, len(cues), 'cues')
    print(f'阶段 3/{stages}：使用 DeepSeek Flash 翻译为简体中文。', flush=True)
    chinese = job / 'zh-CN.srt'
    if not chinese.exists():
        translation_record = work / 'translation.json'
        translator = DeepSeekTranslator(
            api_key=api_key, model='deepseek-flash',
            source_language=settings['source_language'], target_language=settings['target_language'],
            cache_dir=job / '.cache' / 'translation',
            progress=translation_progress,
            cancel_check=check_cancel,
            status=translation_status_reporter(translation_record, code,
                                               console=not getattr(args, 'events', False)),
        )
        try:
            texts = translator.translate(cues)
        except TranslationError as error:
            raise RuntimeError(
                f'{error} 已缓存 {translator.completed_cues}/{len(cues)} 条，'
                f'重跑同一番号可继续。诊断记录：{translation_record}'
            ) from None
        write_srt(chinese, cues, translated=texts, source_path=original)
    else:
        print('复用已完成的中文字幕。')
        progress('translation', len(cues), len(cues), 'cues')
    validate_outputs(original, chinese)
    print(f'原始字幕和中文字幕已保存：{job}')
    if args.publish:
        stage('upload', '正在上传原始字幕和中文字幕到私有 GitHub 仓库。', job_dir=job)
        print('阶段 4/4：上传原始字幕和中文字幕到 GitHub。', flush=True)
        publish(job, settings)
    stage('cleanup', '正在清理中间文件，保留视频和两份字幕。', job_dir=job)
    cleanup_completed_job(job, path, settings)
    completion_message = '视频和两份字幕已保存，GitHub 上传和清理均完成。' if args.publish \
        else '视频和两份字幕已保存并清理完成；本次未上传 GitHub。'
    stage('complete', completion_message, job_dir=job, skipped=[] if args.publish else ['upload'])
    return job


def translation_progress(done: int, total: int) -> None:
    progress('translation', done, total, 'cues')
    print(f'翻译进度：{done}/{total}', flush=True)


def translation_status_reporter(record: Path, code: str, *, console: bool = True):
    """Persist only technical counters/reasons; never API bodies or credentials."""
    reasons = {
        'length': '模型输出达到长度限制',
        'content_filter': 'DeepSeek 内容过滤',
        'refusal': 'DeepSeek 拒绝返回翻译',
        'tool_calls': 'API 意外返回工具调用',
        'unknown': 'API 返回未知结束原因',
        'invalid_format': '字幕返回格式不符合要求',
        'empty_response': 'API 返回空内容',
        'api_error': 'API 返回错误',
        'insufficient_system_resource': 'DeepSeek 推理资源不足',
        'aborted': 'DeepSeek 生成中断',
        'network': 'API 网络连接或读取失败',
        'http_error': 'API HTTP 错误',
        'cache_error': '本地翻译缓存保存失败',
        'repetition': '模型生成异常重复内容，已提前停止请求',
        'source_repetition': '原文包含长重复片段，将按原文次数翻译还原',
    }
    numbers = ('first_id', 'last_id', 'cue_count', 'attempt', 'max_attempts',
               'http_status', 'completed_cues', 'total_cues', 'requested_max_tokens',
               'prompt_tokens', 'completion_tokens', 'total_tokens', 'reasoning_tokens',
               'content_chars', 'content_whitespace_chars', 'longest_char_run',
               'elapsed_seconds', 'received_chars')
    warned = False

    def report(data: dict) -> None:
        nonlocal warned
        if not isinstance(data, dict) or not isinstance(data.get('status'), str) or data['status'] not in {
                'request', 'waiting', 'retry', 'split', 'cached', 'completed', 'failed'}:
            return
        state = {'version': 1, 'code': code, 'status': data['status']}
        for name in numbers:
            if type(data.get(name)) is int and data[name] >= 0:
                state[name] = data[name]
        if isinstance(data.get('reason'), str) and data['reason'] in reasons:
            state['reason'] = data['reason']
        for name, allowed in {
            'requested_model': {'deepseek-flash', 'other'},
            'reported_model': {'deepseek-flash', 'deepseek-v4-flash', 'deepseek-v4.1-flash',
                               'DeepSeek-V4.1-Flash', 'deepseek-v4-pro', 'unknown'},
            'finish_reason': {'stop', 'length', 'content_filter', 'tool_calls',
                              'insufficient_system_resource', 'aborted', 'unknown'},
        }.items():
            if isinstance(data.get(name), str) and data[name] in allowed:
                state[name] = data[name]
        try:
            atomic_json(record, state)
            if state['status'] != 'waiting' or state.get('elapsed_seconds', 0) % 5 == 0:
                with record.with_suffix('.jsonl').open('a', encoding='utf-8', newline='\n') as handle:
                    handle.write(json.dumps(state, ensure_ascii=False) + '\n')
        except OSError:
            # A diagnostic write must not discard a paid, already cached result.
            if not warned:
                print('警告：翻译诊断记录暂时无法保存；已完成翻译缓存不受影响。', flush=True)
                warned = True
        span = f"第 {state.get('first_id', '?')}–{state.get('last_id', '?')} 条"
        completed = f"已完成 {state.get('completed_cues', 0)}/{state.get('total_cues', 0)} 条"
        reason = reasons.get(state.get('reason'), '返回结果异常')
        if state.get('http_status'):
            reason += f"（HTTP {state['http_status']}）"
        status = state['status']
        if status == 'request':
            message = f"正在请求翻译{span}（第 {state.get('attempt', 1)}/{state.get('max_attempts', 3)} 次）；{completed}。"
        elif status == 'retry':
            message = f"{span}：{reason}，正在有限重试；{completed}。"
        elif status == 'split':
            message = f"{span}：{reason}，缩小该批后继续；{completed}。" if 'reason' in state \
                else f"{span}：继续已保存的分批任务；{completed}。"
        elif status == 'failed':
            message = f"{span}翻译停止：{reason}；{completed}，已有缓存保留。"
        elif status == 'waiting':
            seconds = state.get('elapsed_seconds', 0)
            if seconds % 5:
                return
            message = f"{span}：API 已等待 {seconds} 秒，收到 {state.get('received_chars', 0)} 个字符；{completed}。"
        else:
            return
        emit('notice', stage='translation', message=message)
        if console:
            print(message, flush=True)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='指定一个本地视频，默认从 cat-catch 根目录选择')
    parser.add_argument('--code', help='番号/视频标识，用作根目录下的文件夹名')
    parser.add_argument('--video-root', type=Path, help='覆盖默认视频根目录')
    parser.add_argument('--preflight', action='store_true', help='只读列出输入 JSON，不要求 Key 或执行任务')
    parser.add_argument('--selection-file', type=Path, help='启动器生成的单番号输入选择列表')
    parser.add_argument('--organize-only', action='store_true', help='只归档本地文件，不识别、翻译或上传')
    parser.add_argument('--doctor', action='store_true', help='检查配置，不下载、不调用 API')
    parser.add_argument('--transcribe-only', action='store_true', help='只识别，不翻译或上传')
    parser.add_argument('--publish', action='store_true', help='校验通过后上传私有仓库')
    parser.add_argument('--no-publish', action='store_true', help='覆盖配置，保留本地结果')
    parser.add_argument('--language', help='识别语言，默认 auto 自动检测；可指定 ja/en 等代码')
    parser.add_argument('--source-language', help='翻译源语言，默认 auto；可指定 Japanese/English')
    parser.add_argument('--events', action='store_true', help='向本地图形界面输出结构化进度')
    parser.add_argument('--cancel-file', type=Path, help='图形界面的任务专属取消标记')
    parser.add_argument('--allow-external-input', action='store_true', help='将明确选中的任意本地视频移动到番号目录')
    args = parser.parse_args()
    try:
        configure_events(events=args.events, cancel_file=args.cancel_file, tool_root=BASE)
        check_cancel()
        settings = read_settings()
        if args.video_root:
            settings['video_root'] = str(args.video_root)
        if args.language:
            settings['language'] = 'auto' if is_auto_language(args.language) else args.language.strip()
        if args.source_language:
            settings['source_language'] = 'auto' if is_auto_language(args.source_language) else args.source_language.strip()
        args.publish = (args.publish or settings['publish']) and not (
            args.no_publish or args.transcribe_only or args.organize_only)
        if args.doctor:
            return doctor(settings)
        if args.selection_file and (args.input or args.code or args.preflight):
            parser.error('--selection-file 不与输入、番号或预检参数混用。')
        if args.preflight:
            inspection = preflight_inputs(args.input or Path(settings['video_root']), settings, args.code)
            print(json.dumps(inspection, ensure_ascii=False))
            return 0
        if args.selection_file:
            tasks = load_selection(args.selection_file)
        else:
            if not args.code:
                raise ValueError('请用 --code 指定番号，或双击 启动.cmd 输入番号。')
            inspection = preflight_inputs(args.input or Path(settings['video_root']), settings, args.code)
            candidates = inspection['groups'][0]['inputs']
            if len(candidates) != 1:
                raise ValueError('根目录有多个视频，请用启动.cmd选择，或通过 --input 指定一个。')
            tasks = [(Path(candidates[0]['path']), normalize_code(args.code))]
        if not args.transcribe_only and not args.organize_only:
            read_api_key(settings)
        for number, (media, code) in enumerate(tasks, 1):
            print(f'开始任务 {number}/{len(tasks)}，标识：{code}。', flush=True)
            if args.organize_only:
                job, _, _ = prepare_job(media, settings, code, allow_external=args.allow_external_input)
                print(f'文件已归档：{job}')
                continue
            args.code = code
            process(media, settings, args)
        return 0
    except KeyboardInterrupt:
        emit('error', message='任务已取消，已有结果保留；重跑同一番号可继续。')
        print('\n任务已取消，已有结果保留在番号目录；重新运行可继续。', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        if args.preflight:
            print(json.dumps({'groups': [], 'error': str(error)}, ensure_ascii=False))
        else:
            emit('error', message=str(error))
            print(f'已停止：{error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
