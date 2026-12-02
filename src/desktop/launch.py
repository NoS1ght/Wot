"""Open the local Wot chat in an Edge application window."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import psutil
from dotenv import dotenv_values


PROJECT = Path(__file__).resolve().parents[2]
APP = PROJECT / 'src/frontend/app.py'
PORT = 8514
URL = f'http://127.0.0.1:{PORT}'


def listener(port):
    return next((conn for conn in psutil.net_connections(kind='tcp')
                 if conn.status == psutil.CONN_LISTEN and conn.laddr.port == port
                 and conn.laddr.ip in ('127.0.0.1', '0.0.0.0', '::')), None)


def owns_app(conn):
    if not conn.pid or conn.laddr.ip != '127.0.0.1':
        return False
    try:
        proc = psutil.Process(conn.pid)
        args = proc.cmdline()
        index = args.index('run')
        return (args[index-2:index] == ['-m', 'streamlit']
                and (Path(proc.cwd()) / args[index+1]).resolve() == APP)
    except (ValueError, IndexError, psutil.Error, OSError):
        return False


def ensure_service(port=PORT):
    existing = listener(port)
    child = None
    if existing and not owns_app(existing):
        raise RuntimeError(f'端口 {port} 被其他程序使用，请释放端口后重新打开 Wot。')
    if not existing:
        runtime = Path(os.environ.get('MEMORY_V3_RUNTIME', PROJECT / 'runtime'))
        logs = runtime / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        settings = dotenv_values(PROJECT.parent / '.env')
        if 'MEMORY_EVIDENCE_FILTER' not in settings:
            env.setdefault('MEMORY_EVIDENCE_FILTER', 'fast')
        with (logs / 'desktop-service.log').open('ab') as output:
            child = subprocess.Popen(
                [sys.executable, '-m', 'streamlit', 'run', str(APP), '--server.address',
                 '127.0.0.1', '--server.port', str(port), '--server.headless', 'true',
                 '--server.runOnSave', 'true'],
                cwd=PROJECT.parent, env=env, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    http = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        if child and child.poll() is not None:
            raise RuntimeError(f'服务未能启动，请查看 {logs / "desktop-service.log"}')
        try:
            with http.open(f'http://127.0.0.1:{port}/_stcore/health', timeout=1) as reply:
                if reply.read(16).strip() == b'ok':
                    bound = listener(port)
                    if bound and owns_app(bound):
                        return
        except (OSError, URLError):
            pass
        time.sleep(.25)
    raise RuntimeError('等待 Wot 本地服务超时，请稍后重新打开。')


def open_window():
    candidates = [shutil.which('msedge.exe')]
    for folder in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA'):
        if os.getenv(folder):
            candidates.append(Path(os.environ[folder]) / 'Microsoft/Edge/Application/msedge.exe')
    edge = next((path for path in candidates if path and Path(path).is_file()), None)
    if not edge:
        raise RuntimeError('未找到 Microsoft Edge，无法打开桌面窗口。')
    ensure_service()
    profile = Path(os.environ['LOCALAPPDATA']) / 'Wot' / 'Window'
    subprocess.Popen([str(edge), f'--app={URL}/', f'--user-data-dir={profile}',
                      '--no-first-run', '--no-default-browser-check'],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    try:
        open_window()
    except Exception as exc:
        sys.exit(str(exc))
