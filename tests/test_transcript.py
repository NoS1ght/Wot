from pathlib import Path
import tempfile
import unittest

from v3.src.backend.store import Store
from v3.src.backend.transcript import page


class TranscriptTests(unittest.TestCase):
    def test_concurrent_finalization_restart_pagination_and_revocation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'chat.db'
            store=Store(path)
            try:
                op=dict(action='ADD',kind='semantic',slot='style.format',text='使用短句',quote='使用短句')
                saved,_=store.commit('prefs',op['text'],[op])
                mid=saved[0]['id']
                for rid in ('one','two'):
                    store.reserve_request('chat',rid,rid)
                    store.claim_request(rid)
                    store.enable_experience(rid,store.epoch(),{})
                    store.record_preview_inputs(rid,store.epoch(),dict(items=[],tokens=0,budget=100),[])
                    store.save_preview('chat',rid,'初答'+rid,'',store.epoch())
                expected=['m:'+str(store.request_info('one')['user_message_id']),'p:one',
                          'm:'+str(store.request_info('two')['user_message_id']),'p:two']
                self.assertEqual([m['id'] for m in page(store.db,'chat')[0]],expected)
                store.add_clarification('chat','one','补充范围','extra')
                for rid in ('two','one'):
                    uid=store.request_info(rid)['user_message_id']
                    receipt=dict(sent=[mid],citation_map={'M1':mid})
                    if rid=='two':receipt['confirmed']=['M1']
                    aid=store.add_answer('chat','初答two' if rid=='two' else '终答one',[],[],uid,
                                         request_id=rid,retrieval=receipt)
                    if rid=='two':confirmed_id=aid
                before=page(store.db,'chat')[0]
                self.assertEqual([m['s'] for m in before],['one','初答one','终答one','补充范围','two','初答two'])
                self.assertEqual(before[-1]['confirmed'],confirmed_id)
                store.commit('settings','改用分段',[dict(op,action='UPDATE',target_id=mid,
                                                       quote='改用分段',text='改用分段')])
                with store.db:store.db.execute('DELETE FROM logs.bubble_retrieval')
            finally:
                store.close()
            store=Store(path)
            try:
                self.assertEqual(page(store.db,'chat')[0],before)
                newest,cursor=page(store.db,'chat',limit=1)
                older,_=page(store.db,'chat',before=cursor,limit=1)
                self.assertEqual(older+newest,before)
                new=next(r['id'] for r in store.memories() if r['text']=='改用分段')
                store.forget(new)
                self.assertFalse(any(m.get('confirmed') or m['s']=='终答one' for m in page(store.db,'chat')[0]))
                store.delete_session('chat')
                self.assertEqual(page(store.db,'chat'),([],None))
            finally:
                store.close()
