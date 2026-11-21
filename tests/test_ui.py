"""Streamlit 界面回归，隔离数据，注入固定模型回包。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from v3.src.backend.store import Store


class InterfaceTests(unittest.TestCase):
    def test_chat_recall_forget_and_sources(self):
        opened=[]
        class TrackedStore(Store):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                opened.append(self)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                env={'MEMORY_V3_RUNTIME':tmp,'MANAGER_MODEL':'test','ANSWER_MODEL':'test',
                     'MANAGER_BASE_URL':'http://test.invalid','ANSWER_BASE_URL':'http://test.invalid'}
                with patch.dict(os.environ,env), patch('v3.src.backend.store.Store',TrackedStore), patch('v3.src.backend.models.Client',autospec=True) as factory:
                    client=factory.return_value
                    client.decompose.return_value=([],{})
                    client.reply.return_value=('已查询。',{})
                    client.plan.return_value=([],{})
                    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'src/frontend/app.py'),default_timeout=30).run()
                    self.assertFalse(app.exception)
                    with patch.dict(os.environ,{'MANAGER_MODEL':''}):
                        app.run()
                        self.assertTrue(app.chat_input[0].disabled)
                        self.assertTrue(any('MANAGER_MODEL' in w.value for w in app.warning))
                    app.run()
                    app.checkbox(key='hybrid').uncheck().run()
                    def send(text,*operations,answer='已查询。'):
                        client.plan.return_value=(list(operations),{})
                        client.reply.return_value=(answer,{})
                        app.chat_input[0].set_value(text).run()
                        app.run()  # 完成 st.rerun 后的组件刷新。
                        self.assertFalse(app.exception,str(app.exception))
                        self.assertFalse(app.error,str(app.error))
                    send('我住在北京',dict(action='ADD',kind='semantic',text='我住在北京',quote='我住在北京'),answer='已记住 [M1]')
                    details=[e for e in app.expander if e.label=='本轮记忆']
                    self.assertEqual(len(details),2)
                    origin=next(b for b in app.button if b.label=='M1')
                    origin.click().run()
                    self.assertFalse(app.exception,str(app.exception))
                    self.assertTrue(any(t.value=='我住在北京' for t in app.text))
                    app.run()
                    send('今天我和小李去了咖啡店，我点了拿铁觉得太甜。我平时更喜欢不加糖的美式。小李喜欢拿铁。',
                         dict(action='ADD',kind='episode',text='在咖啡店点了拿铁',quote='我点了拿铁觉得太甜'),
                         dict(action='ADD',kind='semantic',text='偏好不加糖的美式',quote='我平时更喜欢不加糖的美式'))
                    def navigate(page):
                        next(b for b in app.button if b.label==page).click().run()
                        self.assertFalse(app.exception,str(app.exception))
                    self.assertFalse(any('语义' in e.label for e in app.expander))
                    navigate('记忆与来源')
                    self.assertTrue(any('语义' in e.label for e in app.expander))
                    self.assertTrue(any('事件' in e.label for e in app.expander))
                    navigate('性格配置')
                    app.text_area[0].set_value('温和，先给结论。').run()
                    next(b for b in app.button if b.label=='保存提示词').click().run()
                    navigate('聊天')
                    next(b for b in app.button if b.label=='新建会话').click().run()
                    app.run()
                    send('我那次点了什么拿铁',answer='你点了拿铁 [M2]')
                    self.assertTrue(any('拿铁' in m.value for m in app.markdown))
                    navigate('记忆与来源')
                    # 确认原始引用可见。
                    self.assertTrue(any('拿铁' in t.value for t in app.text))
                    navigate('聊天')
                    self.assertIn('温和，先给结论。',app.session_state['last']['messages'][0]['content'])
                    send('忘掉全部',*[dict(action='DELETE',target_id=i) for i in (1,2,3)],dict(action='CLEAR_CONTEXT'))
                    self.assertEqual(opened[-1].memories(),[])
                    self.assertFalse(app.code and any('记忆证据' in c.value for c in app.code))
                    send('我住在哪里')
                    self.assertEqual(opened[-1].memories(),[])
            finally:
                for store in opened:
                    store.close()


if __name__=='__main__':
    unittest.main()
