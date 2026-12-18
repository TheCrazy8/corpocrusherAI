"""Dependency-free tests for the training dataset pipeline."""
import unittest
from train_model import normalize, prompt_key, split_examples, read_jsonl, encode, HERE


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in messages)
        return text + ("assistant:" if add_generation_prompt else "")
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class Tests(unittest.TestCase):
    def test_data(self):
        self.assertEqual(normalize({"instruction":"Hi","output":"Hello"})[-1]["content"], "Hello")
        self.assertIsNone(normalize({"messages":[{"role":"assistant","content":"bad"}]}))
        self.assertIsNone(normalize({"prompt":"hello","completion":42}))
        self.assertIsNone(normalize({"messages":[{"role":"user","content":"hi"},{"role":"user","content":"again"},{"role":"assistant","content":"ok"}]}))
    def test_split(self):
        a = normalize({"prompt":"my question","completion":"answer 1"})
        b = normalize({"prompt":"MY QUESTION","completion":"answer 2"})
        c = normalize({"prompt":"another","completion":"answer 3"})
        train, val = split_examples([a, a, b, c], 42)
        self.assertEqual(len(train)+len(val), 3)
        self.assertFalse({prompt_key(x) for x in train} & {prompt_key(x) for x in val})
    def test_mask(self):
        row = normalize({"prompt":"ask", "completion":"answer"})
        record = encode(row, FakeTokenizer(), 512)
        response = [chr(i) for i in record["labels"] if i != -100]
        self.assertEqual("".join(response), "answer\n")
        self.assertIsNone(encode(row, FakeTokenizer(), 1))
    def test_seed(self):
        self.assertGreaterEqual(len(read_jsonl(HERE / "training_examples.jsonl")), 30)


if __name__ == "__main__":
    unittest.main()
