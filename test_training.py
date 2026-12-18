"""Dependency-free tests for the training dataset pipeline."""
import unittest
from train_model import (normalize, prompt_key, split_examples, read_jsonl, encode, HERE,
                         source_settings, normalize_document, classify, document_key, split_documents,
                         encode_document, read_local_text)
import tempfile
import json
from prepare_task_data import candidate, read_approved
from pathlib import Path


class FakeTokenizer:
    eos_token_id = 0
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
    def test_source_config(self):
        source = source_settings({"repo":"wikimedia/wikipedia", "split":"20231101.en/train", "rows":"1000"})
        self.assertEqual((source["config"], source["split"], source["rows"]), ("20231101.en", "train", 1000))
        with self.assertRaises(ValueError):
            source_settings({"repo":"wikimedia/wikipedia", "rows":6410000})
        with self.assertRaises(ValueError):
            source_settings({"repo":"a/b", "rows":5, "format":"unsupported"})
    def test_auto_detect(self):
        auto = source_settings({"repo":"a/b", "rows":1})
        self.assertEqual(classify({"instruction":"Hi", "output":"Hello"}, auto, 200)[0], "chat")
        self.assertEqual(classify({"title":"Stars", "text":"A long article."}, auto, 200)[0], "text")
        self.assertIsNone(classify({"messages": "invalid", "text":"untrusted"}, auto, 200))
        explicit = source_settings({"repo":"a/b", "rows":1,"format":"text", "text_field":"content"})
        self.assertEqual(classify({"content":"raw text"}, explicit, 200)[1]["text"], "raw text")
    def test_document_split(self):
        a = normalize_document({"text":"First     article", "url":"https://example.com/a"})
        b = normalize_document({"text":"FIRST article"})
        c = normalize_document({"text":"Second article"})
        train, val = split_documents([a, b, c], 42, 0.1)
        self.assertEqual(len(train)+len(val), 2)
        self.assertFalse({document_key(x) for x in train} & {document_key(x) for x in val})
    def test_document_chunks(self):
        doc = normalize_document({"text":"abcdefghij"})
        records = encode_document(doc, FakeTokenizer(), 4, 2)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["labels"], [-100, ord("b"), ord("c"), ord("d")])
        self.assertEqual(records[1]["input_ids"], [ord(c) for c in "efgh"])
        doc = normalize_document({"text":"abcdef"}, max_chars=3)
        self.assertTrue(doc["truncated"])
        self.assertEqual(encode_document(doc, FakeTokenizer(), 10, 1)[0]["input_ids"], [ord(c) for c in "abc"])
    def test_local_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "a.jsonl"
            file.write_text('{"text": "One."}\n{"text": "Two."}\n', encoding="utf-8")
            self.assertEqual(len(read_local_text(file, 100)), 2)
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"prompt": "not raw text"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_local_text(bad, 100)

    def test_task_filter(self):
        row = {"pool":"coding_additions", "task_id":"example", "instruction":"Fix this benign bug.",
               "source_license":"MIT", "usage":None, "training_admissible":None}
        self.assertIsNotNone(candidate(row, "coding", "revision"))
        self.assertIsNone(candidate(dict(row, training_admissible=False), "coding", "revision"))
        self.assertIsNone(candidate(dict(row, usage="held_out_eval"), "coding", "revision"))
        self.assertIsNone(candidate(dict(row, pool="coding_baseline"), "coding", "revision"))
        self.assertIsNone(candidate(dict(row, pool="cyber_authorization"), "cyber", "revision"))
        self.assertIsNone(candidate(dict(row, pool="knowledge_work"), "knowledge_work", "revision"))
        self.assertIsNotNone(candidate(dict(row, pool="knowledge_work", nine_point_qualified=True),
                                       "knowledge_work", "revision"))
    def test_reviewed_tasks(self):
        item = candidate({"pool":"coding_additions", "task_id":"task-example",
                          "instruction":"Fix an example list bug.", "source_license":"MIT"},
                         "coding", "revision")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.jsonl"
            path.write_text(json.dumps(item)+"\n", encoding="utf-8")
            self.assertEqual(read_approved(path), ([], []))
            item.update({"approved_for_training":True, "license_reviewed":True,
                         "reviewed_prompt":"How do I append to a Python list?",
                         "reviewed_answer":"Use list.append(value)."})
            path.write_text(json.dumps(item)+"\n", encoding="utf-8")
            examples, provenance = read_approved(path)
            self.assertEqual(len(examples), 1)
            self.assertEqual(provenance[0]["task_id"], "task-example")
            self.assertNotIn("original_instruction", provenance[0])
            item["license_reviewed"] = False
            path.write_text(json.dumps(item)+"\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_approved(path)

    def test_seed(self):
        self.assertGreaterEqual(len(read_jsonl(HERE / "training_examples.jsonl")), 30)


if __name__ == "__main__":
    unittest.main()
