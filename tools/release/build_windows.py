r"""Build a clean portable Wot ZIP using a pristine CPython 3.11 x64 embedded runtime.

From v3: python tools/release/build_windows.py --runtime C:\build\python --output D:\releases\Wot-Windows-x64.zip
The runtime must have the CPU dependencies installed in Lib/site-packages and
python311._pth must include python311.zip, ., Lib/site-packages, .. and import site.
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT = Path(__file__).resolve().parents[2]
RELEASE = PROJECT / 'tools' / 'release'
SKIP_DIRS = {'__pycache__', '.git', 'runtime', 'logs', 'node_modules', 'tests', '.cache'}
SKIP_SUFFIXES = {'.pyc', '.pyo', '.pdb', '.lib', '.whl', '.pth', '.sqlite', '.sqlite3',
                 '.db', '.log', '.safetensors', '.gguf', '.onnx', '.pt', '.bin'}


def files(root):
    for folder, dirs, names in os.walk(root):
        parent = Path(folder)
        # Some Windows wheels ship required DLLs in a hidden .libs directory.
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and (d == '.libs' or not d.startswith('.')))
        for name in sorted(names):
            src = parent / name
            if name.startswith('.') or name == 'direct_url.json' or src.suffix.lower() in SKIP_SUFFIXES:
                continue
            if src.is_symlink() or not src.resolve().is_relative_to(root):
                raise ValueError(f'Unexpected link: {src}')
            yield src


def build(runtime, output):
    if output.is_relative_to(PROJECT) or output.is_relative_to(runtime):
        raise ValueError('Choose an output ZIP outside the checkout and runtime')
    if output.exists() or output.suffix.lower() != '.zip':
        raise ValueError('Choose a new .zip path')
    for name in ('python.exe', 'python311.dll', 'python311.zip', 'LICENSE.txt'):
        if not (runtime / name).is_file():
            raise ValueError(f'Missing {name}')
    paths = (runtime / 'python311._pth').read_text(encoding='utf-8-sig').splitlines()
    if set(paths) != {'python311.zip', '.', 'Lib/site-packages', '..', 'import site'}:
        raise ValueError('Check isolated python311._pth paths')
    compiler = Path(os.environ['WINDIR']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        exe = Path(tmp) / 'Wot.exe'
        subprocess.run([compiler, '/nologo', '/target:winexe', '/platform:x64', '/codepage:65001',
                        '/out:' + str(exe), '/win32icon:' + str(PROJECT / 'src/frontend/wot.ico'),
                        '/reference:System.Windows.Forms.dll', PROJECT / 'src/desktop/Wot.cs'], check=True)
        archive = Path(tmp) / 'Wot.zip'
        with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=4) as package:
            package.write(exe, 'Wot/Wot.exe')
            package.writestr('Wot/models/Qwen3-Embedding-0.6B/', b'')
            for name in ('api-settings.example', '首次使用.txt', '停止试用服务.cmd'):
                package.write(RELEASE / name, 'Wot/' + name)
            for name in ('__init__.py', 'tools/__init__.py', 'tools/release/stop_trial.py'):
                package.write(PROJECT / name, 'Wot/v3/' + name)
            for src in files(PROJECT / 'src'):
                if src.suffix in {'.py', '.js', '.css', '.html', '.jpg', '.ico', '.LICENSE'}:
                    package.write(src, 'Wot/v3/' + src.relative_to(PROJECT).as_posix())
            for src in files(runtime):
                rel = src.relative_to(runtime)
                if rel.parts[:2] == ('Lib', 'site-packages') and (
                    rel.parts[2] in ('pip', 'bin') or rel.parts[2].startswith('pip-')
                    or rel.parts[2:4] == ('torch', 'include')
                ):
                    continue
                package.write(src, 'Wot/python/' + rel.as_posix())
        with ZipFile(archive) as check:
            bad = check.testzip()
            if bad:
                raise ValueError(f'Corrupt ZIP member: {bad}')
        archive.rename(output)
    print(output, output.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.runtime.resolve(), args.output.resolve())
