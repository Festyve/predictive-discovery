"""Explicit, optional tests for the non-MLX path. No weights or network."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from study.core import common, rules
from study.portable import forward, proposals, qa


class ToyTokenizer:
    """Single token per character, ignoring spaces except before grammar symbols."""
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) % 128 for c in text if c != " "])

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


class PortableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=512, tie_word_embeddings=False)
        cls.model = Qwen2ForCausalLM(config).eval()
        cls.tok = ToyTokenizer()

    @torch.inference_mode()
    def test_direct_and_cached(self):
        m = self.model
        inputs = torch.tensor([[1, 6, 3, 4, 5], [3, 5, 3, 7, 1]])
        expected = m(inputs, output_hidden_states=True, use_cache=False)
        h, logits, _ = forward(m, inputs, capture=True)
        torch.testing.assert_close(h, expected.hidden_states[3][:, -1])
        torch.testing.assert_close(logits, expected.logits[:, -1])
        _, _, cache = forward(m, inputs[:, :-1])
        _, cont, _ = forward(m, inputs[:, -1:], cache)
        torch.testing.assert_close(cont, logits)
        old, changed, _ = forward(m, inputs, shift=torch.ones(32), capture=True)
        torch.testing.assert_close(h, old)
        self.assertFalse(torch.allclose(changed, logits))
        _, again, _ = forward(m, inputs)
        torch.testing.assert_close(again, logits)

    def test_free_generation(self):
        rows = [{"text": "Who?", "aliases": ["Example"], "id": "1"},
                {"text": "Where?", "aliases": ["Example"], "id": "2"}]
        states, output = qa(self.model, self.tok, rows, 2)
        self.assertEqual(states.shape, (2, 32))
        self.assertEqual([r["id"] for r in output], ["1", "2"])
        self.assertTrue(all(len(r["answer"]) <= 12 for r in output))

    def test_search_streams(self):
        for task in rules.TASKS:
            states, rows = proposals(self.model, self.tok, task, 0, torch.zeros(32), 4)
            self.assertEqual(states.shape, (12, 32))
            self.assertTrue(np.isfinite(states).all())
            # Identical interventions share Gumbels, hence identical proposals.
            self.assertTrue(all(row["steer"] == row["standard"] for row in rows))
            old = common.read_jsonl(common.DATA / "qwen_search.jsonl")
            old = [r for r in old if r["task"] == task and r["setting"] == 0]
            self.assertEqual([r["grammar"] for r in old], [r["grammar"] for r in rows])
            self.assertEqual([r["parent"] for r in old], [r["parent"] for r in rows])


if __name__ == "__main__":
    unittest.main()
