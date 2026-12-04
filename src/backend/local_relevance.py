"""On-demand loopback llama.cpp server for the optional relevance judge."""
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit

import requests


DEFAULT_MODEL = 'qwen3.5-9b-q4_k_m'
DEFAULT_BASE = 'http://127.0.0.1:8528/v1'
_startup = threading.Lock()


def ensure_server(settings, base, model):
    url = urlsplit(base)
    if url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port or url.path != '/v1':
        raise RuntimeError('本地相关性服务须使用 http://127.0.0.1:端口/v1')
    with _startup, requests.Session() as http:
        http.trust_env = False
        def status():
            try:
                response = http.get(base + '/models', timeout=(1, 3), allow_redirects=False)
            except requests.ConnectionError:
                return 'offline'
            except requests.Timeout:
                return 'loading'
            if response.status_code == 503:
                return 'loading'
            if response.ok:
                try:
                    if any(row.get('id') == model for row in response.json()['data']):
                        return 'ready'
                except (ValueError, KeyError, TypeError):
                    pass
            raise RuntimeError('本地端口已被其他服务使用，或模型名称不匹配')

        state = status()
        if state == 'ready':
            return
        child = None
        if state == 'offline':
            binary = Path(settings.get('LOCAL_RELEVANCE_EXE', ''))
            weights = Path(settings.get('LOCAL_RELEVANCE_GGUF', ''))
            if not binary.is_file() or not weights.is_file():
                raise RuntimeError('本地相关性服务未启动，或未配置推理程序与 GGUF 权重')
            args = [str(binary), '-m', str(weights), '--alias', model, '--host', '127.0.0.1',
                    '--port', str(url.port), '-dev', settings.get('LOCAL_RELEVANCE_DEVICE', 'Vulkan0'),
                    '-c', '16384', '-np', '1', '-ub', '128', '--fit', 'on', '--fit-target', '768',
                    '--reasoning-budget', '0', '--no-webui', '--cors-origins', 'localhost',
                    '--sleep-idle-seconds', '300']
            try:
                with (binary.parent / 'relevance-server.log').open('ab') as log:
                    child = subprocess.Popen(args, cwd=binary.parent, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            except OSError as exc:
                raise RuntimeError('本地相关性推理程序启动失败') from exc
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            if status() == 'ready':
                return
            if child is not None and child.poll() is not None:
                raise RuntimeError('本地模型加载失败，请查看 relevance-server.log')
            time.sleep(.4)
        raise RuntimeError('等待本地相关性推理服务超时')
