"""Publish one pair of subtitles in an isolated Git checkout using gh authentication."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Callable

from subtitle_io import load_srt


ARCHIVE_FILES = ('original.srt', 'zh-CN.srt')
ARCHIVE_DIRECTORY = 'subtitles'


def _archive_directory(checkout: Path, code: str) -> Path:
    """Reject a remote directory that could redirect writes outside its expected path."""
    checkout = checkout.resolve()
    parent = checkout / ARCHIVE_DIRECTORY
    archive = parent / code
    for path in (parent, archive):
        is_junction = getattr(path, 'is_junction', lambda: False)
        if path.is_symlink() or is_junction() or path.resolve() != path:
            raise ValueError('远端字幕目录含有符号链接或异常路径，停止上传。')
        if path.exists() and not path.is_dir():
            raise ValueError('远端字幕目录不是普通文件夹，停止上传。')
    parent.mkdir(exist_ok=True)
    archive.mkdir(exist_ok=True)
    return archive


def _invoke(command: list[str], *, cwd: Path | None, env: dict) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=180)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError('GitHub 上传连接超时，请检查网络后重跑同一番号。') from error


def _checked(command: list[str], action: str, *, cwd: Path | None = None, env: dict) -> str:
    result = _invoke(command, cwd=cwd, env=env)
    if result.returncode:
        # Do not print subprocess output, credential helpers or command lines.
        raise RuntimeError(f'{action}失败（退出码 {result.returncode}）；请检查网络及 gh 登录权限。')
    return result.stdout.strip()


def _metadata(repo: str, env: dict) -> dict:
    raw = _checked(['gh', 'api', f'repos/{repo}', '--jq',
                    '{private: .private, branch: .default_branch, push: .permissions.push}'],
                   '读取 GitHub 仓库信息', env=env)
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get('private') is not True:
        raise RuntimeError('目标 GitHub 仓库必须是私有仓库，已停止上传。')
    if data.get('push') is not True:
        raise RuntimeError('当前 gh 登录账号没有目标仓库的写入权限。')
    if not isinstance(data.get('branch'), str) or not data['branch']:
        raise RuntimeError('GitHub 仓库没有有效的默认分支。')
    return data


def _cleanup(workspace: Path, scratch: Path) -> None:
    if workspace.resolve() == scratch or not workspace.resolve().is_relative_to(scratch):
        raise ValueError('GitHub 临时目录清理路径超出工具工作目录。')

    def remove_readonly(function, name, _error) -> None:
        path = Path(name).resolve()
        if path != workspace and not path.is_relative_to(workspace):
            raise ValueError('GitHub 临时文件清理路径超出本次工作目录。')
        os.chmod(name, stat.S_IREAD | stat.S_IWRITE)
        function(name)

    try:
        # Git pack files can be read-only on Windows.
        shutil.rmtree(workspace, onerror=remove_readonly)
    except OSError:
        # A locked temporary file must not turn a successful push into an upload error.
        print(f'提示：临时字幕目录暂未清理：{workspace}', flush=True)


def publish_subtitles(job: Path, repo: str, tool_root: Path, *,
                      cancel_check: Callable[[], None] | None = None) -> str:
    check = cancel_check or (lambda: None)
    check()
    if not isinstance(repo, str) or not re.fullmatch(
            r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9][A-Za-z0-9_.-]{0,99}', repo):
        raise ValueError('请配置 owner/repository 格式的 github_repo。')
    if not shutil.which('git') or not shutil.which('gh'):
        raise RuntimeError('自动上传需要 Git 和 GitHub CLI（gh）。')
    job = job.resolve()
    code = job.name
    if not re.fullmatch(r'[a-z]+-[0-9]+', code):
        raise ValueError('上传目录必须使用小写番号，例如 abc-123。')
    for name in ARCHIVE_FILES:
        source = (job / name).resolve()
        if source.parent != job or not source.is_file():
            raise ValueError('待上传字幕必须位于当前番号目录内。')
    original, chinese = (load_srt(job / name) for name in ARCHIVE_FILES)
    if [(c.index, c.start_ms, c.end_ms) for c in original] != [
            (c.index, c.start_ms, c.end_ms) for c in chinese]:
        raise ValueError('原始字幕和中文字幕的编号或时间轴不一致，停止上传。')

    # Keep an inherited GIT_DIR/INDEX_FILE/config from redirecting the isolated checkout.
    env = {name: value for name, value in os.environ.items() if not name.startswith('GIT_')}
    env.update({'GH_HOST': 'github.com', 'GIT_TERMINAL_PROMPT': '0', 'GCM_INTERACTIVE': 'never',
                'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull})
    metadata = _metadata(repo, env)
    check()
    branch = metadata['branch']
    account = json.loads(_checked(['gh', 'api', 'user', '--jq', '{login: .login, id: .id}'],
                                 '读取 GitHub 登录账号', env=env))
    check()
    if not isinstance(account, dict):
        raise RuntimeError('无法确定当前 GitHub 登录账号的提交身份。')
    login, account_id = account.get('login'), account.get('id')
    if not isinstance(login, str) or not re.fullmatch(r'[A-Za-z0-9-]+', login) \
            or not isinstance(account_id, int):
        raise RuntimeError('无法确定当前 GitHub 登录账号的提交身份。')
    remote = f'https://github.com/{repo}.git'
    tool_root = tool_root.resolve()
    scratch = (tool_root / '.work' / 'publish').resolve()
    if scratch == tool_root or not scratch.is_relative_to(tool_root):
        raise ValueError('GitHub 临时目录必须位于工具的 .work 目录内。')
    scratch.mkdir(parents=True, exist_ok=True)
    env['GIT_CEILING_DIRECTORIES'] = str(scratch)

    # A new checkout on each retry preserves unrelated files added by another writer.
    for attempt in range(2):
        check()
        workspace = Path(tempfile.mkdtemp(prefix='github-', dir=scratch)).resolve()
        if workspace == scratch or not workspace.is_relative_to(scratch):
            raise ValueError('GitHub 临时目录超出工具工作目录。')
        try:
            checkout = workspace / 'repo'
            git = ['git', '-c', 'credential.helper=', '-c',
                   'credential.helper=!gh auth git-credential', '-c', 'core.autocrlf=false',
                   '-c', f'core.hooksPath={workspace / "disabled-hooks"}',
                   '-c', 'commit.gpgsign=false', '-c', f'user.name={login}',
                   '-c', f'user.email={account_id}+{login}@users.noreply.github.com']
            _checked([*git, 'check-ref-format', '--branch', branch], '检查仓库分支', cwd=workspace, env=env)
            heads = _checked([*git, 'ls-remote', '--heads', remote], '读取仓库分支', cwd=workspace, env=env)
            check()
            refs = {line.split('\t', 1)[1] for line in heads.splitlines() if '\t' in line}
            if refs:
                if f'refs/heads/{branch}' not in refs:
                    raise RuntimeError('远端默认分支不存在，请检查仓库设置。')
                _checked([*git, 'clone', '--depth', '1', '--single-branch', '--no-tags',
                          '--branch', branch, remote, str(checkout)], '取得仓库最新字幕', cwd=workspace, env=env)
            else:
                _checked([*git, 'init', '--initial-branch', branch, str(checkout)],
                         '建立空仓库首个提交目录', cwd=workspace, env=env)
                _checked([*git, 'remote', 'add', 'origin', remote], '设置上传地址',
                         cwd=checkout, env=env)
            check()
            archive = _archive_directory(checkout, code)
            for name in ARCHIVE_FILES:
                # Only the two allowlisted SRT files enter this temporary checkout.
                descriptor, temporary = tempfile.mkstemp(prefix='.subtitle-', dir=archive)
                try:
                    with os.fdopen(descriptor, 'wb') as target, (job / name).open('rb') as source:
                        shutil.copyfileobj(source, target)
                    # Replace a remote symlink itself rather than following it when writing.
                    os.replace(temporary, archive / name)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            files = [f'{ARCHIVE_DIRECTORY}/{code}/{name}' for name in ARCHIVE_FILES]
            _checked([*git, 'add', '--force', '--', *files], '暂存两份字幕', cwd=checkout, env=env)
            _checked([*git, 'update-index', '--chmod=-x', '--', *files],
                     '设置字幕文件属性', cwd=checkout, env=env)
            entries = _checked([*git, 'ls-files', '--stage', '-z', '--', *files],
                               '检查暂存字幕类型', cwd=checkout, env=env)
            staged = [entry for entry in entries.split('\0') if entry]
            staged_paths = {entry.partition('\t')[2] for entry in staged}
            if len(staged) != len(files) or staged_paths != set(files) or any(
                    not entry.startswith('100644 ') for entry in staged):
                raise RuntimeError('远端字幕路径含有符号链接或异常文件类型，停止上传。')
            changed = _checked([*git, 'diff', '--cached', '--name-only', '-z'],
                               '检查字幕改动', cwd=checkout, env=env)
            if not (set(changed.split('\0')) - {''}) <= set(files):
                raise RuntimeError('暂存区包含允许上传范围之外的文件，停止上传。')
            if not changed:
                print(f'仓库已包含相同字幕：{repo}/{ARCHIVE_DIRECTORY}/{code}。', flush=True)
                return f'https://github.com/{repo}/tree/{branch}/{ARCHIVE_DIRECTORY}/{code}'
            check()
            _checked([*git, 'commit', '-m', f'Archive subtitles {code}'],
                     '创建字幕提交', cwd=checkout, env=env)
            current = _metadata(repo, env)
            if current['branch'] != branch:
                raise RuntimeError('仓库默认分支在上传期间发生变化，请重跑同一番号。')
            check()
            pushed = _invoke([*git, 'push', 'origin', f'HEAD:refs/heads/{branch}'],
                             cwd=checkout, env=env)
            if pushed.returncode == 0:
                print(f'已上传原始字幕和中文字幕：{repo}/{ARCHIVE_DIRECTORY}/{code}。', flush=True)
                return f'https://github.com/{repo}/tree/{branch}/{ARCHIVE_DIRECTORY}/{code}'
            response = (pushed.stdout + pushed.stderr).casefold()
            if not any(reason in response for reason in ('non-fast-forward', 'fetch first', '[rejected]')):
                raise RuntimeError(f'推送字幕失败（退出码 {pushed.returncode}）；请检查网络及 gh 登录权限。')
            if attempt == 0:
                print('仓库有新的提交，正在取得最新状态后重试上传。', flush=True)
        finally:
            # This directory was generated under the checked scratch directory; never remove media.
            _cleanup(workspace, scratch)
    raise RuntimeError('仓库在上传期间再次更新，请重跑同一番号继续上传。')
