from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from eval_context import evaluation_anchors, load_release
from model import GPT, GPTConfig


class ContextEvalTests(unittest.TestCase):
    def test_anchors_repeat_and_fit(self):
        a = evaluation_anchors(100, 32, 8, 42)
        self.assertTrue((a >= 32).all() and (a < 100).all())
        self.assertTrue((a == evaluation_anchors(100, 32, 8, 42)).all())
        with self.assertRaises(ValueError):
            evaluation_anchors(32, 32, 1, 42)

    def test_load_tied_release(self):
        cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4,
                        n_embd=32, position_encoding="rope", local_window=4)
        model = GPT(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
            state = {k: v.contiguous().clone() for k, v in model.state_dict().items()
                     if k != "lm_head.weight"}
            save_file(state, str(root / "model.safetensors"))
            loaded = load_release(root, torch.device("cpu"))
            x = torch.randint(0, 64, (1, 12))
            with torch.no_grad():
                torch.testing.assert_close(loaded(x)[0], model(x)[0])
