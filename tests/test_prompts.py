"""Conversation-mode turns: splitting what the model writes, and the context size of a dataset."""

import unittest

from doppelbot.prompts import conversation_messages, conversation_window, split_turn

SPEAKERS = ("Ana", "Bruno")


class SplitTurnTest(unittest.TestCase):
    def test_one_line(self):
        self.assertEqual(split_turn("Bruno: bora", SPEAKERS), ("Bruno", ["bora"]))

    def test_several_messages_in_one_turn(self):
        self.assertEqual(split_turn("Bruno: kkkk\nsim\n\nbora", SPEAKERS), ("Bruno", ["kkkk", "sim", "bora"]))

    def test_stops_at_the_other_speaker(self):
        self.assertEqual(split_turn("Bruno: bora\nAna: que horas?\nBruno: 7", SPEAKERS), ("Bruno", ["bora"]))

    def test_same_speaker_named_again_is_the_same_turn(self):
        self.assertEqual(split_turn("Bruno: bora\nBruno: 7?", SPEAKERS), ("Bruno", ["bora", "7?"]))

    def test_no_name(self):
        self.assertEqual(split_turn("  bora\n", SPEAKERS), (None, ["bora"]))

    def test_line_cap(self):
        self.assertEqual(len(split_turn("\n".join(["a"] * 20), SPEAKERS)[1]), 8)


class ConversationWindowTest(unittest.TestCase):
    def test_counts_turns_not_lines(self):
        for lang in ("pt", "en"):
            history = ["Ana: oi\ntudo bem?", "Bruno: tudo", "Ana: que bom\nbora sair?\nsábado?"]
            user = conversation_messages(history, SPEAKERS, lang)[1]["content"]
            self.assertEqual(conversation_window(user, SPEAKERS), 3)

    def test_unknown_prompt(self):
        self.assertIsNone(conversation_window("something else", SPEAKERS))


if __name__ == "__main__":
    unittest.main()
