"""真实 bge 的小规模对比；固定数据/问题/模型，不调用 LLM。"""
import json
import statistics
import tempfile
import time
from pathlib import Path

from v3.src.backend.models import config
from v3.src.backend.retrieval import Index, encoder
from v3.src.backend.store import Store


def main():
    import memory as baseline
    model=config().get('BGE_MODEL','BAAI/bge-small-zh-v1.5')
    embed=encoder(model)
    embed.encode(['模型预热'],normalize_embeddings=True,show_progress_bar=False)
    # 两版使用同一个已加载模型，排除模型加载/下载耗时。
    baseline.load_embedder=lambda _:embed
    queries=['我在哪个城市住过','我的咖啡偏好是什么','我计划什么时候旅行','我的项目用什么数据库','我在学习什么课程']
    texts=[f'记录{i}：用户在项目{i}中使用SQLite数据库，学习知识表示，计划2027年01月到城市{i}旅行，喜欢无糖美式。' for i in range(96)]
    with tempfile.TemporaryDirectory() as tmp:
        store=Store(Path(tmp)/'bench.db')
        for text in texts:
            store.commit('benchmark',text,[dict(action='ADD',kind='semantic',text=text,quote=text)])
        rows=store.memories()
        index=Index(store,model,embed)
        cold_start=time.perf_counter()
        index.search(queries[0])
        cold_ms=(time.perf_counter()-cold_start)*1000
        base_times,new_times=[],[]
        for query in queries:
            began=time.perf_counter()
            baseline.retrieve(query,rows,top_k=6,hybrid=True,model_name=model)
            base_times.append((time.perf_counter()-began)*1000)
            began=time.perf_counter()
            index.search(query,top_k=6)
            new_times.append((time.perf_counter()-began)*1000)
        before=index.counts.copy()
        extra='新增记录：用户计划2027年02月去成都。'
        store.commit('benchmark',extra,[dict(action='ADD',kind='episode',text=extra,quote=extra)])
        _,incremental=index.search('成都计划')
        restarted=Index(store,model,embed)
        _,reload_metric=restarted.search('成都计划')
        result={'model':model,'device':'cpu','memories':96,'queries':len(queries),
            'baseline':'旧版 memory.retrieve：每次重建BM25并编码所有文档',
            'v3':'持久化文档向量，暖索引复用；每次仍编码查询',
            'cold_index_ms':round(cold_ms,2),
            'baseline_ms':[round(x,2) for x in base_times], 'v3_warm_ms':[round(x,2) for x in new_times],
            'baseline_median_ms':round(statistics.median(base_times),2),'v3_warm_median_ms':round(statistics.median(new_times),2),
            'warm_retrieval_speedup':round(statistics.median(base_times)/statistics.median(new_times),2),
            'baseline_document_encodes_for_queries':len(rows)*len(queries),
            'v3_document_encodes_for_queries':before['document_encodes']-len(rows),
            'new_memory_document_encodes':incremental['document_encodes'],
            'restart_document_encodes':reload_metric['document_encodes'],
            'scope':'合成文本、小规模单进程；不含LLM/网络/真实缓存，不代表端到端加速或回答准确率。'}
        store.close()
    path=Path(__file__).resolve().parents[1] / 'runtime/reports/benchmark_results.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
