import unittest
from unittest.mock import Mock

from app.server import Handler


class TestHandler(unittest.TestCase):
    def test_send_ignores_client_disconnect(self):
        handler = object.__new__(Handler)
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        handler.wfile = Mock()
        handler.wfile.write.side_effect = BrokenPipeError

        handler._send(200, b"{}", "application/json")
