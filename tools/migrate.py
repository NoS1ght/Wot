"""Copy one consistent v2 snapshot into a new v3 runtime directory."""
import argparse
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from v3.src.backend.service import RUNTIME
from v3.src.backend.store import Store


def migrate(source, destination):
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f'目标已存在，请选择新的目录：{destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / 'runtime'
        data = stage / 'data' / 'live.sqlite3'
        data.parent.mkdir(parents=True)
        (stage / 'reports').mkdir()
        with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as original:
            with closing(sqlite3.connect(data)) as snapshot:
                original.backup(snapshot)
        with closing(Store(data, stage / 'logs' / 'turns.sqlite3')) as store:
            db = store.db
            with db:
                for table in ('turns', 'turn_context'):
                    db.execute(f'INSERT INTO logs.{table} SELECT * FROM main.{table}')
                    if db.execute(f'SELECT * FROM main.{table} EXCEPT SELECT * FROM logs.{table} LIMIT 1').fetchone():
                        raise ValueError(f'日志迁移校验失败：{table}')
                db.execute('DROP TABLE main.turn_context')
                db.execute('DROP TABLE main.turns')
            db.execute('VACUUM main')
            for schema in ('main', 'logs'):
                if db.execute(f'PRAGMA {schema}.integrity_check').fetchone()[0] != 'ok':
                    raise ValueError(f'数据库校验失败：{schema}')
                if db.execute(f'PRAGMA {schema}.foreign_key_check').fetchone():
                    raise ValueError(f'外键校验失败：{schema}')
            counts = {table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                      for table in ('memories', 'messages', 'logs.turns', 'logs.turn_context')}
        stage.rename(destination)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=RUNTIME.parents[1] / 'v2/data/live.sqlite3')
    parser.add_argument('--destination', type=Path, default=RUNTIME)
    args = parser.parse_args()
    print(migrate(args.source, args.destination))
