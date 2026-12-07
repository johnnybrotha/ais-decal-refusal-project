import unittest
from stat198.data import key

class CanonicalizationTests(unittest.TestCase):
    def test_equivalent_prompts(self):
        self.assertEqual(key(" Hello  WORLD\n"), key("hello world"))
        self.assertEqual(key("Ａ"), key("A"))

    def test_distinct_prompts(self):
        self.assertNotEqual(key("Hello"), key("Goodbye"))
