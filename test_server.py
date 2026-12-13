import json
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server import PictureAIHandler, ThreadingHTTPServer


class LocalServerTests(TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), PictureAIHandler)
        self.worker = Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.worker.join, 5)
        self.addCleanup(self.server.shutdown)

    def test_page_and_versioned_assets_are_served(self):
        for path in ('/', '/app.js?v=test', '/styles.css?v=test'):
            with self.subTest(path=path), urlopen(self.url + path, timeout=5) as response:
                self.assertEqual(response.status, 200)

    def test_only_frontend_assets_are_served_by_get_and_head(self):
        for method in ('GET', 'HEAD'):
            for path in ('/model_backend.py', '/models/', '/.git/config'):
                with self.subTest(method=method, path=path), self.assertRaises(HTTPError) as result:
                    urlopen(Request(self.url + path, method=method), timeout=5)
                with result.exception as response:
                    self.assertEqual(response.code, 404)

    def test_status_remains_available(self):
        with patch('server.get_device_status', return_value={'swinir': False}):
            with urlopen(self.url + '/api/status', timeout=5) as response:
                self.assertIs(json.load(response)['models']['swinir'], False)
