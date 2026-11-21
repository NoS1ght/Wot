"""Guard the UI/backend dependency boundary and the on-disk layout."""
import ast
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from v3.src.backend.store import Store


class LayoutTests(unittest.TestCase):
    def test_frontend_imports_only_the_service_and_backend_has_no_ui_imports(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        for path in src.rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or '']
                elif isinstance(node, ast.Import):
                    modules = [name.name for name in node.names]
                else:
                    continue
                for module in modules:
                    if path.parent.name == 'backend':
                        self.assertFalse(module.startswith(('streamlit', 'v3.src.frontend')), path)
                    elif module.startswith('v3.src.backend'):
                        self.assertEqual(module, 'v3.src.backend.service', path)

    def test_logs_are_separate_and_forgetting_clears_reopened_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data/live.sqlite3'
            logs = Path(tmp) / 'logs/turns.sqlite3'
            with closing(Store(data, logs)) as store:
                store.commit('s', '喜欢咖啡', [dict(action='ADD', kind='semantic', text='喜欢咖啡', quote='喜欢咖啡')])
                store.log_metrics('s', {}, {'input': '喜欢咖啡'})
            with closing(sqlite3.connect(data)) as main, closing(sqlite3.connect(logs)) as log:
                self.assertIsNone(main.execute("SELECT name FROM sqlite_master WHERE name IN ('turns','turn_context')").fetchone())
                self.assertEqual(log.execute('SELECT count(*) FROM turn_context').fetchone()[0], 1)
            with closing(Store(data, logs)) as store:
                store.forget(1)
            with closing(sqlite3.connect(logs)) as log:
                self.assertEqual(log.execute('SELECT count(*) FROM turn_context').fetchone()[0], 0)
