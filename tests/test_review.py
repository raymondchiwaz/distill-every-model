"""Exercise the token-gated review workspace against a temporary vault."""
from http.client import HTTPConnection
from threading import Thread
from urllib.parse import parse_qs, urlencode, urlsplit

from dem.models import CaptureEvent
from dem.review import UI_ASSETS, _start_review
from tests.test_all import TempEnv


class TestReview(TempEnv):
    def setUp(self):
        super().setUp()
        self.config.set("review", "port", 0)
        self.server, address = _start_review(self.config, self.vault)
        self.token = urlsplit(address).query
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        super().tearDown()

    def request(self, path, *, form=None, status=200, auth=True):
        connection = HTTPConnection(*self.server.server_address, timeout=5)
        if auth:
            path += ("&" if "?" in path else "?") + self.token
        try:
            connection.request("GET" if form is None else "POST", path, body=urlencode(form, doseq=True) if form else "")
            response = connection.getresponse()
            self.assertEqual(response.status, status)
            data = response.read()
            return response.getheader("Location") if status == 303 else data
        finally:
            connection.close()

    def pair(self, chat, turn, prompt="pending", reply="pending", held=False):
        for index, (role, decision) in enumerate((("prompt", prompt), ("response", reply))):
            text = f"{chat} {turn} {role}"
            self.vault.add_capture(CaptureEvent(
                id=f"{chat}-{turn}-{role}", source="codex", surface="codex", conversation_id=chat,
                turn_index=turn * 2 + index, role=role, text=text, redacted_text=text, consent=decision,
                quarantine_reason="sensitive" if held and role == "response" else None,
                metadata={"history_turn": f"{chat}-{turn}"},
            ))

    def test_local_assets_require_review_token(self):
        home = self.request("/")
        self.assertIn(b"Choose a chat source", home)
        for path in UI_ASSETS:
            self.assertIn(path.encode(), home)
            self.request(path, auth=False, status=401)
            self.assertTrue(self.request(path))

    def test_approved_pairs_must_share_a_turn(self):
        self.pair("chat", 1, "approved", "rejected")
        self.pair("chat", 2, "pending", "approved")
        self.pair("chat", 3, "approved", "approved", held=True)
        self.assertEqual(self.vault.history_chats("chat")[0]["approved"], 0)
        self.assertNotIn(b'id="chat-export"', self.request("/"))
        self.vault.edit_capture("chat-2-prompt", "Edited prompt")
        self.assertEqual(self.vault.history_chats("chat")[0]["approved"], 1)
        self.assertIn(b"1 approved pair", self.request("/?state=approved"))

    def test_queues_respect_paused_chats_and_quarantine(self):
        self.pair("visible", 1)
        self.pair("paused", 1, "approved", "redacted")
        self.pair("paused", 2)
        self.vault.set_history_chat_enabled("paused", False)
        self.pair("held", 1, "approved", held=True)
        pending = self.request("/?state=pending")
        self.assertIn(b"visible 1 prompt", pending)
        self.assertNotIn(b"paused 1 prompt", pending)
        self.assertNotIn(b"held 1 prompt", pending)
        self.assertNotIn(b"paused 1 prompt", self.request("/?state=approved"))
        self.assertIn(b"paused 1 prompt", self.request("/?state=off"))
        quarantined = self.request("/?state=quarantined")
        self.assertIn(b"held 1 prompt", quarantined)
        self.assertNotIn(b"visible 1 prompt", quarantined)
        self.assertNotIn(b"held 1 response", self.request("/chat?chat=held"))

    def test_review_keeps_search_and_returns_to_message(self):
        self.pair("example", 1)
        filters = "source=codex&state=pending&q=exam"
        location = self.request("/approve?id=example-1-prompt&" + filters, form={}, status=303)
        self.assertEqual(urlsplit(location).fragment, "message-example-1-prompt")
        self.assertIn(filters, location)
        html = self.request(location.split("#")[0], auth=False)
        self.assertIn(b'id="message-example-1-prompt"', html)
        self.assertIn(b'href="#message-example-1-response"', html)
        self.assertIn(b'view=library&amp;source=codex&amp;state=pending&amp;q=exam', html)

    def test_bulk_review_keeps_selection_and_excludes_hidden_chats(self):
        self.pair("match", 1)
        self.pair("other", 1)
        location = self.request("/chats/approve?state=pending&q=match",
                                form={"chat_id": ["match", "other"]}, status=303)
        params = parse_qs(urlsplit(location).query)
        self.assertNotIn("state", params)
        self.assertEqual(params["q"], ["match"])
        self.assertEqual(self.vault.history_chats("other")[0]["pending"], 2)
        self.assertIn(b'data-approved checked', self.request(location, auth=False))
        self.assertEqual(self.vault.stats()["publishes"], 0)
