import importlib.util
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from custom_sources import (
    is_gated_or_auth_error,
    iter_local_files,
    iter_local_pretrain_texts,
    iter_local_sft_rows,
    record_to_pretrain_text,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class CustomSourcesTests(unittest.TestCase):
    def test_gsm8k_rows_keep_clean_worked_solution_and_answer(self):
        from sft_data import SOURCES, turns_from

        source = next(source for source in SOURCES if source["name"] == "gsm8k")
        self.assertEqual(source["repo"], "openai/gsm8k")
        self.assertEqual(source["config"], "main")
        self.assertEqual(source["split"], "train")
        self.assertEqual(source["license"], "MIT")

        turns = turns_from({
            "question": "How many clips were sold?",
            "answer": "She sold 48/2 = <<48/2=24>>24 clips in May.\n#### 72",
        }, "gsm8k")

        self.assertEqual(turns, [
            ("user", "Solve this math problem. Show concise calculations and give a final answer.\n\nHow many clips were sold?"),
            ("assistant", "She sold 48/2 = 24 clips in May.\nAnswer: 72"),
        ])
        self.assertIsNone(turns_from({
            "question": "Malformed math item?",
            "answer": "The answer is probably 3.",
        }, "gsm8k"))

    def test_gsm8k_answer_parser_prefers_final_answer_and_handles_commas(self):
        from eval_gsm8k import extract_numeric_answer

        self.assertEqual(
            extract_numeric_answer("First calculate 4 + 5 = 9.\nAnswer: 1,234"),
            "1234",
        )
        self.assertEqual(extract_numeric_answer("No numeric answer here."), None)

    def test_pretrain_local_files_jsonl_json_txt_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("Nederlandse tekst over netwerken en beveiliging. " * 5, encoding="utf-8")
            (root / "b.md").write_text("# Security\n\nAlways validate untrusted user inputs carefully. " * 4, encoding="utf-8")
            (root / "c.jsonl").write_text(
                json.dumps({"text": "Eerste regel in het Nederlands en Engels voor pretraining. " * 4}) + "\n"
                + json.dumps({"instruction": "Leg TLS uit.", "output": "TLS versleutelt verkeer tussen client en server. " * 3}) + "\n",
                encoding="utf-8",
            )
            (root / "d.json").write_text(
                json.dumps([{"content": "Structured JSON array document with sufficient length for filtering. " * 3}]),
                encoding="utf-8",
            )
            files = iter_local_files([str(root)])
            self.assertEqual(len(files), 4)
            texts = list(iter_local_pretrain_texts([str(root)], min_chars=40))
            self.assertEqual(len(texts), 5)

    def test_sft_local_rows_jsonl_and_wrapped_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sft.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "Hoi"}, {"role": "assistant", "content": "Hallo!"}]}) + "\n",
                encoding="utf-8",
            )
            (root / "wrapped.json").write_text(
                json.dumps({"records": [{"instruction": "Wat is DNS?", "output": "Het vertaalt domeinnamen naar IP-adressen."}]}),
                encoding="utf-8",
            )
            rows = list(iter_local_sft_rows([str(root)]))
            self.assertEqual(len(rows), 2)
            self.assertIn("messages", rows[0])
            self.assertIn("instruction", rows[1])

    def test_record_to_pretrain_text_formats_conversations(self):
        txt = record_to_pretrain_text({
            "conversations": [
                {"from": "human", "value": "Explain CSRF."},
                {"from": "gpt", "value": "Cross-site request forgery tricks a browser."},
            ]
        })
        self.assertIn("Explain CSRF.", txt)
        self.assertIn("Cross-site request forgery", txt)

    def test_gated_error_detection(self):
        self.assertTrue(is_gated_or_auth_error(RuntimeError("401 Client Error: Unauthorized for gated repo")))
        self.assertTrue(is_gated_or_auth_error(PermissionError("Access to dataset is gated (403 Forbidden)")))
        self.assertFalse(is_gated_or_auth_error(ValueError("Malformed JSON line")))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "requires torch and numpy")
class TorchPipelineTests(unittest.TestCase):
    def test_doctor_runs_before_checkpoint_directory_exists(self):
        from runtime_utils import print_doctor

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "checkpoints" / "fresh-run"
            with contextlib.redirect_stdout(io.StringIO()) as output:
                print_doctor(missing)
            report = output.getvalue()
            self.assertIn("ALETHEIA ENVIRONMENT DOCTOR", report)
            self.assertIn("Free Disk", report)

    def test_atomic_save_and_pick_newest_valid_checkpoint(self):
        import torch
        from runtime_utils import atomic_torch_save, pick_resume_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            atomic_torch_save({"model": {"w": torch.tensor([1.0])}, "step": 100}, d / "best.pt")
            atomic_torch_save({"model": {"w": torch.tensor([2.0])}, "step": 250}, d / "last.pt")
            atomic_torch_save({"model": {"w": torch.tensor([3.0])}, "step": 310}, d / "interrupt.pt")
            path, payload = pick_resume_checkpoint(d)
            self.assertTrue(path.endswith("interrupt.pt"))
            self.assertEqual(payload["step"], 310)

            # Corrupt interrupt.pt -> should fall back to last.pt (step 250)
            (d / "interrupt.pt").write_bytes(b"corrupted")
            path2, payload2 = pick_resume_checkpoint(d)
            self.assertTrue(path2.endswith("last.pt"))
            self.assertEqual(payload2["step"], 250)

    def test_rng_save_and_restore(self):
        import random
        import numpy as np
        import torch
        from runtime_utils import capture_rng_state, restore_rng_state

        py_rng = random.Random(42)
        _ = py_rng.random()
        _ = np.random.rand(3)
        _ = torch.rand(3)
        snap = capture_rng_state(py_rng=py_rng)

        expected_py = py_rng.random()
        expected_np = float(np.random.rand())
        expected_th = float(torch.rand(1).item())

        # Advance RNGs further, then restore
        _ = py_rng.random()
        _ = np.random.rand(5)
        _ = torch.rand(5)
        restore_rng_state(snap, py_rng=py_rng)

        self.assertEqual(py_rng.random(), expected_py)
        self.assertEqual(float(np.random.rand()), expected_np)
        self.assertEqual(float(torch.rand(1).item()), expected_th)

    def test_auto_vram_profiles_cover_8gb_to_24gb(self):
        from runtime_utils import auto_pretrain_config, auto_sft_config

        cfg_8 = auto_pretrain_config("775m", vram_gb=8.0, bf16_supported=True, bnb_available=True)
        self.assertEqual(cfg_8["weight_dtype"], "bf16")
        self.assertEqual(cfg_8["checkpoint"], "full")
        self.assertEqual(cfg_8["block_size"], 512)

        cfg_16 = auto_pretrain_config("775m", vram_gb=16.0, bf16_supported=True, bnb_available=True)
        self.assertEqual(cfg_16["checkpoint"], "selective")
        self.assertEqual(cfg_16["optimizer"], "adamw8bit")
        self.assertEqual(cfg_16["block_size"], 1024)

        cfg_24 = auto_pretrain_config("775m", vram_gb=24.0, bf16_supported=True, bnb_available=True)
        self.assertEqual(cfg_24["checkpoint"], "none")
        self.assertEqual(cfg_24["optimizer"], "adamw")
        self.assertEqual(cfg_24["weight_dtype"], "fp32")

        sft_8 = auto_sft_config(767_000_000, vram_gb=8.0, bf16_supported=True, bnb_available=True)
        self.assertEqual(sft_8["weight_dtype"], "bf16")
        self.assertEqual(sft_8["checkpoint"], "full")

    def test_kv_cache_matches_full_forward_and_masked_ce(self):
        import torch
        import torch.nn.functional as F
        from model import GPT, GPTConfig

        for pos_enc, n_kv in (("rope", 2), ("learned", 0)):
            cfg = GPTConfig(
                vocab_size=64, block_size=32, n_layer=2, n_head=4,
                n_kv_head=n_kv, n_embd=32, position_encoding=pos_enc,
            )
            model = GPT(cfg).eval()
            idx = torch.randint(0, 64, (1, 10))
            with torch.no_grad():
                full_logits, _ = model(idx)
                logits_prefill, kv = model(idx[:, :7], use_cache=True)
                self.assertTrue(torch.allclose(full_logits[:, :7], logits_prefill, atol=1e-5))
                for pos in range(7, 10):
                    step_logits, kv = model(idx[:, pos:pos + 1], past_kv=kv, use_cache=True)
                    self.assertTrue(torch.allclose(full_logits[:, pos:pos + 1], step_logits, atol=1e-5))

        # Check masked chunked CE matches reference F.cross_entropy
        cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, position_encoding="rope")
        model = GPT(cfg).eval()
        x = torch.randint(0, 64, (2, 16))
        y = torch.randint(0, 64, (2, 16))
        m = torch.randint(0, 2, (2, 16))
        m[:, -1] = 1
        with torch.no_grad():
            logits, _ = model(x)
            _, chunked_loss = model(x, y, m)
            ref = (F.cross_entropy(logits.view(-1, 64).float(), y.view(-1), reduction="none") * m.view(-1).float()).sum() / m.sum().clamp(min=1)
            self.assertTrue(torch.allclose(chunked_loss, ref, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
