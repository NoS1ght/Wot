"""在独立进程里投递提醒；所有到期写入在同一个 SQLite 事务中完成。"""
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from .secretary import deliver

def start_worker(path):
    return subprocess.Popen([sys.executable,'-m','v3.src.backend.scheduler',str(path),'--attached'],stdin=subprocess.PIPE,
        cwd=Path(__file__).resolve().parents[3],
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def run(path, attached=False):
    disconnected = threading.Event()
    if attached:
        def watch_parent():
            sys.stdin.buffer.read()
            disconnected.set()
        threading.Thread(target=watch_parent,daemon=True).start()
    db = sqlite3.connect(path,timeout=30)
    try:
        while True:
            deliver(db)
            if (not attached or disconnected.is_set()) and not db.execute("SELECT 1 FROM tasks WHERE status='pending' LIMIT 1").fetchone():
                return
            time.sleep(2)
    finally:
        db.close()

if __name__=='__main__':
    run(sys.argv[1],'--attached' in sys.argv)

