"""The Chats screen's library on temporary folders.

    uv run python -m unittest discover tests
"""

import base64
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from doppelbot.web.chats import ChatError, ChatLibrary, DemoChatLibrary

CHAT = "25/06/2025 14:03 - Ana: oi, tudo bem?\n25/06/2025 14:05 - Eu: tudo sim, e você?\n26/06/2025 09:00 - Ana: bora!\n"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def iphone_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("_chat.txt", "[25/06/2025, 14:03:12] Bruno: hey\n[25/06/2025, 14:04:00] Eu: hi\n")
    return buffer.getvalue()


class ChatLibraryTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.raw, self.removed = root / "raw", root / "removed"
        self.raw.mkdir()
        self.changes = 0
        self.busy = False
        self.library = ChatLibrary(self.raw, self.removed, "Eu", blocked=lambda: self.busy,
                                   on_change=lambda: setattr(self, "changes", self.changes + 1))

    def tearDown(self):
        self.folder.cleanup()

    def test_check_does_not_save(self):
        summary = self.library.check("WhatsApp Chat with Ana.txt", b64(CHAT.encode()))
        self.assertEqual((summary["name"], summary["messages"], summary["first"], summary["last"]),
                         ("Ana", 3, "2025-06-25", "2025-06-26"))
        self.assertEqual(list(self.raw.iterdir()), [])

    def test_add_new_category_and_list(self):
        result = self.library.add("WhatsApp Chat with Ana.txt", b64(CHAT.encode()), "Amiga")
        self.assertEqual(result["added"], "Amiga/WhatsApp Chat with Ana.txt")
        self.assertEqual((self.raw / "Amiga" / "WhatsApp Chat with Ana.txt").read_text(), CHAT)
        self.assertEqual([(c["name"], [x["name"] for x in c["chats"]]) for c in result["categories"]], [("Amiga", ["Ana"])])
        self.assertEqual(self.changes, 1)

    def test_iphone_zip_gets_a_name_and_duplicates_get_a_number(self):
        first = self.library.add("_chat.zip", b64(iphone_zip()), "Amigo")["added"]
        second = self.library.add("_chat.zip", b64(iphone_zip()), "Amigo")["added"]
        self.assertEqual((first, second), ("Amigo/WhatsApp Chat with Bruno.zip", "Amigo/WhatsApp Chat with Bruno (2).zip"))

    def test_move_and_remove_never_delete(self):
        path = self.library.add("WhatsApp Chat with Ana.txt", b64(CHAT.encode()), "Amiga")["added"]
        moved = self.library.move(path, "Amigo")
        self.assertEqual([c["name"] for c in moved["categories"]], ["Amigo"])  # the empty folder is gone
        self.library.remove("Amigo/WhatsApp Chat with Ana.txt")
        self.assertTrue((self.removed / "Amigo" / "WhatsApp Chat with Ana.txt").is_file())
        self.assertEqual(self.library.listing()["categories"], [])

    def test_refuses_bad_input(self):
        good = b64(CHAT.encode())
        for filename, data, category, code in [
            ("notes.pdf", good, "Amiga", "bad_file"),
            ("WhatsApp Chat with Ana.txt", "not base64!", "Amiga", "bad_file"),
            ("WhatsApp Chat with Ana.txt", b64(b"just some text"), "Amiga", "no_messages"),
            ("WhatsApp Chat with Ana.txt", good, "../outside", "bad_category"),
            ("WhatsApp Chat with Ana.txt", good, ".hidden", "bad_category"),
            ("WhatsApp Chat with Ana.txt", good, "a/b", "bad_category"),
        ]:
            with self.assertRaises(ChatError) as caught:
                self.library.add(filename, data, category)
            self.assertEqual(str(caught.exception).split(":")[0], code, (filename, category))
        self.assertEqual(list(self.raw.iterdir()), [])

    def test_paths_stay_inside_raw(self):
        (self.raw.parent / "secret.txt").write_text(CHAT)
        for path in ["../secret.txt", "/etc/passwd", "Amiga/../../secret.txt", "secret.txt"]:
            with self.assertRaises(ChatError):
                self.library.remove(path)
        self.assertTrue((self.raw.parent / "secret.txt").is_file())

    def test_refuses_changes_while_a_run_reads_the_data(self):
        self.busy = True
        with self.assertRaises(ChatError) as caught:
            self.library.add("WhatsApp Chat with Ana.txt", b64(CHAT.encode()), "Amiga")
        self.assertEqual(str(caught.exception), "preparing")


class DemoChatLibraryTest(unittest.TestCase):
    def test_in_memory(self):
        names = []
        library = DemoChatLibrary(["Amiga", "Amigo"], on_change=names.append)
        added = library.add("WhatsApp Chat with Ana.txt", b64(CHAT.encode()), "Trabalho")
        self.assertIn("Trabalho", [c["name"] for c in added["categories"]])
        self.assertEqual(names[-1], ["Amiga", "Amigo", "Trabalho"])


if __name__ == "__main__":
    unittest.main()
