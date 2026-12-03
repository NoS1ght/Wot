"""Stop only this portable installation before copying its data folder."""
import sqlite3
from contextlib import closing
from pathlib import Path

import psutil
from v3.src.desktop.launch import PROJECT, listener, owns_app


def main():
    db=(PROJECT/'runtime/data/live.sqlite3').resolve()
    conn=listener(8515)
    if conn and not owns_app(conn):
        raise SystemExit('端口正在被其他程序使用。')
    if conn:
        proc=psutil.Process(conn.pid)
        with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as reader:
            if reader.execute("""SELECT 1 FROM turn_requests WHERE owner_pid=? AND status IN
                    ('queued','running') LIMIT 1""",(proc.pid,)).fetchone():
                raise SystemExit('还有对话正在处理，请等回复结束后再试。')
            if reader.execute("SELECT 1 FROM derivation_jobs WHERE state='running' LIMIT 1").fetchone():
                raise SystemExit('正在后台整理记忆，请稍后再试。')
        proc.terminate()
        proc.wait(15)
    for proc in psutil.process_iter(['name']):
        try:
            if (proc.info['name'] or '').lower() not in ('python.exe','pythonw.exe'):
                continue
            args=proc.cmdline()
            if len(args)>=4 and args[1:3]==['-m','v3.src.backend.scheduler'] and Path(args[3]).resolve()==db:
                proc.terminate()
                proc.wait(15)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            continue
    print('试用服务已停止，可以压缩整个 Wot 文件夹。')


if __name__=='__main__':
    main()
