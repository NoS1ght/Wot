"""合成案例的真实接口检查（会消耗 API 额度），所有记忆写入临时库。"""
import json
import tempfile
from pathlib import Path

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client, config, clock
from v3.src.backend.store import Store


def main():
    settings=config()
    reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        store=Store(Path(tmp)/'live-check.db')
        engine=Engine(store,Client(settings),settings.get('BGE_MODEL','BAAI/bge-small-zh-v1.5'))
        def run(session,text):
            result=engine.turn(session,text,hybrid=True,top_k=10)
            reports.append({'input':text,'answer':result['answer'],'metrics':result['metrics'],
                            'kinds':[m['kind'] for m in result['memories']]})
            print(json.dumps({'input':text,'answer':result['answer'],'receipts':result['receipts']},ensure_ascii=False),flush=True)
            return result
        run('coffee','今天我和小李去了学校旁的咖啡店。我点了拿铁，喝完觉得太甜了。我平时更喜欢不加糖的美式。小李说他喜欢拿铁。')
        memories=store.memories()
        assert any(m['kind']=='episode' and '小李' in m['text'] for m in memories), memories
        assert any(m['kind']=='semantic' and '美式' in m['text'] for m in memories), memories
        recalled=run('new-session','我那次实际点了什么？请引用原话。')
        assert '拿铁' in recalled['answer'], recalled['answer']
        run('travel','我住在北京。下个月我要去成都。')
        run('travel','下下个月我要去上海。')
        assert any(m['kind']=='episode' and m['state']=='plan' and m['event_start']==clock()['下个月']['start'] and '成都' in m['text'] for m in store.memories())
        run('travel','忘掉我下个月去成都，除非我说明我要外出否则我一定在家。')
        memories=store.memories()
        assert not any('成都' in m['text'] for m in memories), memories
        assert any('在家' in m['text'] for m in memories), memories
        assert any('上海' in m['text'] for m in memories), memories
        assert any('北京' in m['text'] for m in memories), memories
        # 独立来源的咖啡偏好不会被出行遗忘连带撤销。
        assert any('美式' in m['text'] for m in memories), memories
        raw=store.commit('history-only','临时口令是测试口令XYZ',[])
        result=run('history-only','忘掉我的临时口令。')
        assert not store.history('history-only')
        assert any(r['action'] in ('FORGET_SOURCE','CLEAR_CONTEXT') for r in result['receipts'])
        store.close()
    output=Path(__file__).resolve().parents[1] / 'runtime/reports/live_validation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'passed':True,'scope':'合成案例；不修改用户记忆库，不代表全面准确率评估','runs':reports},ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: real manager/answer, separate episode+semantic, cross-session quote, dated plans, forgetting/default rule',flush=True)


if __name__=='__main__':
    main()
