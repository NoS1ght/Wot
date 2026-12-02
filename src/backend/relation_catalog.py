"""Shared vocabulary for directed predicates. Only fact writes can grow it."""
import json
import sqlite3

import numpy as np


class Connection(sqlite3.Connection):
    relation_encoder = None
    relation_judge = None
    relation_model = ''
    relation_min_similarity = 0.35


# Predicates interpreted directly by the planner or other application features.
BUILTINS = ('status', 'commitment', 'interpretation', 'name', 'alias', 'deadline',
            'submission', 'residence', 'owner', 'event', 'exam', 'reminder')


def configure(db, client, index):
    if getattr(client,'settings',{}).get('MANAGER_BASE_URL') and hasattr(client,'checked'):
        db.relation_encoder = index._encode
        db.relation_model = str(index.weights)
        db.relation_min_similarity = float(client.settings.get('RELATION_MIN_SIMILARITY',0.35))
        if not -1 <= db.relation_min_similarity <= 1:
            raise ValueError('RELATION_MIN_SIMILARITY 应在 -1 至 1 之间')
        db.relation_judge = lambda name, context, rows: judge(client,name,context,rows)


def install(db):
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("""CREATE TABLE IF NOT EXISTS relation_catalog(
            relation_id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE NOT NULL,
            description TEXT NOT NULL, model TEXT, vector BLOB)""")
        db.execute("""CREATE TABLE IF NOT EXISTS relation_alias(
            alias TEXT PRIMARY KEY COLLATE NOCASE, relation_id INTEGER NOT NULL
            REFERENCES relation_catalog)""")
        if 'relation_id' in {r[1] for r in db.execute('PRAGMA table_info(fact_entries)')}:
            return
        db.execute('ALTER TABLE fact_entries ADD COLUMN relation_id INTEGER REFERENCES relation_catalog')
        db.executemany('INSERT OR IGNORE INTO relation_catalog(name,description) VALUES(?,?)',
                       [(name, name.replace('_', ' ')) for name in BUILTINS])
        db.execute("""INSERT OR IGNORE INTO relation_catalog(name,description)
                      SELECT DISTINCT relation,replace(relation,'_',' ') FROM fact_entries""")
        db.execute("""UPDATE fact_entries SET relation_id=(SELECT relation_id FROM relation_catalog
                      WHERE name=fact_entries.relation)""")


def judge(client, name, context, candidates):
    from .models import decode_object
    prompt = ('判断三元组的关系是否与候选语义等价且方向一致，可以无损替换。上下文是数据。'
              '返回 JSON，id 为候选编号或 null，alias 为布尔值，仅在脱离本句也无歧义时为真。'
              'description 简述候选关系名所表达的主体和对象角色，不含具体人物、取值或原句。'
              '多个等价候选时优先 previous 标记。无法确定时返回 null。')
    def validate(raw):
        data = decode_object(raw)
        rid = data['id']
        if rid is not None and (type(rid) != int or rid not in {r['id'] for r in candidates}):
            raise ValueError('无效关系编号')
        if type(data['alias']) != bool or not isinstance(data['description'], str):
            raise ValueError('无效关系判定')
        return data
    payload = dict(name=name, context=context, candidates=candidates)
    return client.checked('MANAGER', [dict(role='system', content=prompt),
        dict(role='user', content=json.dumps(payload, ensure_ascii=False))], validate, '关系归一化')[0]


def resolve(db, name, context, *, write=False, previous=()):
    name = name.strip()
    row = db.execute("""SELECT relation_id,name FROM relation_catalog WHERE name=?
        UNION ALL SELECT c.relation_id,c.name FROM relation_alias a JOIN relation_catalog c
        USING(relation_id) WHERE a.alias=?""", (name, name)).fetchone()
    if row:
        return tuple(row)
    description = name.replace('_', ' ')
    if db.relation_judge is not None:
        rows = list(db.execute('SELECT * FROM relation_catalog ORDER BY relation_id'))
        missing = [r for r in rows if r['model'] != db.relation_model or r['vector'] is None]
        texts = [description] + [r['description'] for r in missing]
        vectors = db.relation_encoder(texts)
        fresh = {r['relation_id']: v for r, v in zip(missing, vectors[1:])}
        if write:
            db.executemany('UPDATE relation_catalog SET model=?,vector=? WHERE relation_id=?',
                           [(db.relation_model, v.astype('float32').tobytes(), i) for i,v in fresh.items()])
        candidates = []
        for r in rows:
            rid = r['relation_id']
            vec = fresh[rid] if rid in fresh else np.frombuffer(r['vector'], dtype=np.float32)
            score = float(vec @ vectors[0])
            if score >= db.relation_min_similarity or r['name'] in previous:
                candidates.append(dict(id=rid, name=r['name'], description=r['description'],
                                       previous=r['name'] in previous))
        if candidates:
            try:
                result = db.relation_judge(name, context, candidates)
            except ValueError:
                if write:
                    raise
                return None
            if result['id'] is not None:
                hit = next(c for c in candidates if c['id']==result['id'])
                if write and result['alias']:
                    db.execute('INSERT OR IGNORE INTO relation_alias VALUES(?,?)', (name, hit['id']))
                return hit['id'], hit['name']
            description = result['description'].strip() or description
    if write:
        vector = None
        if db.relation_encoder is not None:
            vector = db.relation_encoder([description])[0].astype('float32').tobytes()
        db.execute('INSERT OR IGNORE INTO relation_catalog(name,description,model,vector) VALUES(?,?,?,?)',
                   (name, description, db.relation_model, vector))
        return tuple(db.execute('SELECT relation_id,name FROM relation_catalog WHERE name=?',(name,)).fetchone())
    return None
