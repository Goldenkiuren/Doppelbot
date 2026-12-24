"""Parser tests on made-up exports in the layouts WhatsApp writes.

    uv run python -m unittest discover tests
"""

import tempfile
import unittest
import zipfile
from datetime import datetime
from pathlib import Path

from doppelbot.whatsapp import (
    chat_name, clean_text, detect_language, other_author, parse_chat, parse_text,
)

LRM, NNBSP = "\u200e", "\u202f"

ANDROID_PT = """\
25/06/2025 14:03 - As mensagens e ligações são protegidas com a criptografia de ponta a ponta.
25/06/2025 14:03 - Ana: oi, tudo bem?
25/06/2025 14:05 - Bruno: tudo sim
e você?
25/06/2025 14:06 - Ana: <Mídia oculta>
25/06/2025 14:07 - Ana: Mensagem apagada
25/06/2025 14:08 - Bruno: vamos amanhã <Mensagem editada>
"""

ANDROID_EN_US = f"""\
6/25/25, 2:03{NNBSP}PM - Messages and calls are end-to-end encrypted. Only people in this chat can read them.
6/25/25, 2:03{NNBSP}PM - Ana: hey, how are you?
6/25/25, 2:05{NNBSP}PM - Bruno: good, and you?
6/25/25, 2:06{NNBSP}PM - Ana: <Media omitted>
6/25/25, 2:07{NNBSP}PM - Ana: This message was deleted
6/25/25, 2:08{NNBSP}PM - Bruno: IMG-20250625-WA0003.jpg (file attached)
look at this
6/25/25, 12:15{NNBSP}AM - Bruno: Missed voice call
6/25/25, 9:30{NNBSP}PM - Bruno: see you tomorrow <This message was edited>
"""

IPHONE_EN = f"""\
[25/06/2025, 14:03:01] Ana: {LRM}Messages and calls are end-to-end encrypted. Only people in this chat can read them.
[25/06/2025, 14:03:12] Ana: hey, what's up?
{LRM}[25/06/2025, 14:04:40] Bruno: {LRM}image omitted
[25/06/2025, 14:05:02] Bruno: {LRM}<attached: 00000012-PHOTO-2025-06-25-14-05-02.jpg>
[25/06/2025, 14:06:00] Bruno: two photos for you
[25/06/2025, 14:07:00] ~{NNBSP}Carla: hi, I'm new here
"""

IPHONE_PT = f"""\
[25/06/2025, 14:03:01] Ana: {LRM}As mensagens e ligações são protegidas com a criptografia de ponta a ponta.
[25/06/2025, 14:03:12] Ana: oi, tudo bem?
{LRM}[25/06/2025, 14:04:40] Bruno: {LRM}imagem ocultada
[25/06/2025, 14:05:02] Bruno: {LRM}<anexado: 00000012-PHOTO-2025-06-25-14-05-02.jpg>
[25/06/2025, 14:06:00] Bruno: não sei, você que sabe
"""


def cleaned(content: str) -> list[tuple[str, str]]:
    return [(m.author, clean_text(m.text)) for m in parse_text(content)]


class ParseTest(unittest.TestCase):
    def test_android_portuguese(self):
        messages = parse_text(ANDROID_PT)
        self.assertEqual([m.author for m in messages], ["Ana", "Bruno", "Ana", "Ana", "Bruno"])
        self.assertEqual(messages[1].text, "tudo sim\ne você?")  # multi-line message
        self.assertEqual(messages[0].timestamp, datetime(2025, 6, 25, 14, 3))
        self.assertEqual([t for _, t in cleaned(ANDROID_PT)], ["oi, tudo bem?", "tudo sim\ne você?", "", "", "vamos amanhã"])

    def test_android_english_us(self):
        messages = parse_text(ANDROID_EN_US)
        self.assertEqual(messages[0].timestamp, datetime(2025, 6, 25, 14, 3))  # month first, PM
        self.assertEqual(messages[5].timestamp, datetime(2025, 6, 25, 0, 15))  # 12 AM is midnight
        self.assertEqual([t for _, t in cleaned(ANDROID_EN_US)],
                         ["hey, how are you?", "good, and you?", "", "", "look at this", "", "see you tomorrow"])

    def test_iphone_english(self):
        messages = parse_text(IPHONE_EN)
        self.assertEqual(messages[1].timestamp, datetime(2025, 6, 25, 14, 3, 12))
        self.assertEqual(messages[-1].author, "Carla")  # "~ Carla" for an unsaved contact
        self.assertEqual([t for _, t in cleaned(IPHONE_EN)],
                         ["", "hey, what's up?", "", "", "two photos for you", "hi, I'm new here"])

    def test_iphone_portuguese(self):
        self.assertEqual([t for _, t in cleaned(IPHONE_PT)], ["", "oi, tudo bem?", "", "", "não sei, você que sabe"])

    def test_date_order(self):
        ambiguous = "03/04/2025 10:00 - Ana: oi\n"
        self.assertEqual(parse_text(ambiguous)[0].timestamp.month, 4)  # day first by default
        us = "3/4/25, 10:00 AM - Ana: hi\n"
        self.assertEqual(parse_text(us)[0].timestamp.month, 3)  # AM/PM: the US layout, month first
        decided = "03/04/2025 10:00 - Ana: hi\n04/13/2025 10:00 - Ana: hi\n"
        self.assertEqual(parse_text(decided)[0].timestamp.month, 3)  # a 13 in the middle decides it
        iso = "2025-04-03 10:00 - Ana: hi\n"
        self.assertEqual(parse_text(iso)[0].timestamp, datetime(2025, 4, 3, 10, 0))

    def test_author_filter(self):
        self.assertEqual({m.author for m in parse_text(ANDROID_PT, authors={"Ana"})}, {"Ana"})


class FileTest(unittest.TestCase):
    def test_zip_and_names(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "WhatsApp Chat - Ana.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("_chat.txt", IPHONE_EN)
                archive.writestr("__MACOSX/._chat.txt", "junk")
                archive.writestr("00000012-PHOTO-2025-06-25-14-05-02.jpg", b"")
            self.assertEqual(len(parse_chat(path)), 6)
            self.assertEqual(chat_name(path), "Ana")
        self.assertEqual(chat_name("WhatsApp Chat with Bruno.txt"), "Bruno")
        self.assertEqual(chat_name("Conversa do WhatsApp com Ana Paula.txt"), "Ana Paula")
        self.assertIsNone(chat_name("_chat.txt"))

    def test_other_author(self):
        messages = parse_text(ANDROID_PT)
        self.assertEqual(other_author(messages, "Bruno"), "Ana")
        self.assertEqual(other_author(messages, "Bruno", hint="Ana"), "Ana")
        self.assertEqual(other_author(messages, "Bruno", hint="Someone else"), "Ana")


class LanguageTest(unittest.TestCase):
    def test_detect(self):
        self.assertEqual(detect_language(["não sei, você que sabe", "tá bom"]), "pt")
        self.assertEqual(detect_language(["what is this", "you have the link"]), "en")


if __name__ == "__main__":
    unittest.main()
