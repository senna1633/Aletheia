import unittest

import torch

from optim import (
    DeviceAdafactor,
    MuonAdamW,
    _newton_schulz,
    _round_to,
    create_optimizer,
)


class DeviceAdafactorTests(unittest.TestCase):
    def test_float32_matches_torch_adafactor(self):
        torch.manual_seed(21)
        a = torch.nn.Parameter(torch.randn(12, 16))
        b = torch.nn.Parameter(a.detach().clone())
        va = torch.nn.Parameter(torch.randn(16))
        vb = torch.nn.Parameter(va.detach().clone())
        ours = DeviceAdafactor([{"params": [a, va], "weight_decay": 0.1}], lr=0.01)
        ref = torch.optim.Adafactor([{"params": [b, vb], "weight_decay": 0.1}],
                                    lr=0.01, eps=(1e-30, 1e-3), foreach=False)
        for _ in range(5):
            g, gv = torch.randn_like(a), torch.randn_like(va)
            a.grad, b.grad = g.clone(), g.clone()
            va.grad, vb.grad = gv.clone(), gv.clone()
            ours.step()
            ref.step()
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(va, vb, atol=1e-6, rtol=1e-5)

    def test_bfloat16_moments_survive_resume_in_float32(self):
        p = torch.nn.Parameter(torch.randn(8, 12, dtype=torch.bfloat16))
        opt = DeviceAdafactor([p], lr=0.01)
        p.grad = torch.randn_like(p)
        opt.step()
        q = torch.nn.Parameter(p.detach().clone())
        resumed = DeviceAdafactor([q], lr=0.01)
        resumed.load_state_dict(opt.state_dict())
        for key in ("row_var", "col_var"):
            self.assertEqual(resumed.state[q][key].dtype, torch.float32)
            torch.testing.assert_close(resumed.state[q][key], opt.state[p][key], rtol=0, atol=0)

    def test_zero_gradient_is_finite(self):
        p = torch.nn.Parameter(torch.ones(8, 12, dtype=torch.bfloat16))
        opt = DeviceAdafactor([p], lr=0.01)
        p.grad = torch.zeros_like(p)
        opt.step()
        self.assertTrue(torch.isfinite(p).all())

    def test_bfloat16_small_updates_accumulate(self):
        torch.manual_seed(4)
        p = torch.nn.Parameter(torch.ones(64, 64, dtype=torch.bfloat16))
        opt = DeviceAdafactor([p], lr=1e-4)
        p.grad = torch.ones_like(p)
        for _ in range(100):
            opt.step()
        self.assertAlmostEqual(p.float().mean().item(), 0.99, delta=0.001)


class FactoredAdafactorTests(unittest.TestCase):
    def test_matrix_state_is_factored_and_parameters_update(self):
        parameter = torch.nn.Parameter(torch.ones(8, 16))
        optimizer = create_optimizer(
            [{"params": [parameter], "weight_decay": 0.0}],
            lr=0.01,
            betas=(0.9, 0.95),
            optimizer_name="adafactor",
        )
        parameter.grad = torch.full_like(parameter, 0.25)
        optimizer.step()

        state = optimizer.state[parameter]
        self.assertEqual(tuple(state["row_var"].shape), (8, 1))
        self.assertEqual(tuple(state["col_var"].shape), (1, 16))
        self.assertNotIn("variance", state)
        self.assertTrue(torch.isfinite(parameter).all())
        self.assertFalse(torch.equal(parameter, torch.ones_like(parameter)))

    def test_vector_uses_unfactored_second_moment(self):
        parameter = torch.nn.Parameter(torch.ones(5))
        optimizer = create_optimizer(
            [{"params": [parameter]}],
            lr=0.01,
            betas=(0.9, 0.95),
            optimizer_name="adafactor",
        )
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        self.assertEqual(tuple(optimizer.state[parameter]["variance"].shape), (5,))


class MuonAdamWTests(unittest.TestCase):
    def test_newton_schulz_output_is_roughly_orthogonal(self):
        torch.manual_seed(0)
        singular_values = torch.linalg.svdvals(_newton_schulz(torch.randn(32, 64)).float())
        self.assertGreater(singular_values.min().item(), 0.5)
        self.assertLess(singular_values.max().item(), 1.5)

    def test_bfloat16_stochastic_rounding_preserves_small_updates(self):
        torch.manual_seed(0)
        values = torch.full((400_000,), 1.0 + 1e-4)
        stochastic = _round_to(values, torch.bfloat16, stochastic=True).float().mean().item()
        nearest = values.to(torch.bfloat16).float().mean().item()
        self.assertAlmostEqual(stochastic, 1.0 + 1e-4, delta=3e-5)
        self.assertEqual(nearest, 1.0)

    def test_muonadamw_learns_bfloat16_matrix(self):
        torch.manual_seed(0)
        weight = torch.nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16) * 0.02)
        target = torch.randn(32, 32)
        optimizer = MuonAdamW(
            [{"params": [weight], "muon": True, "weight_decay": 0.1}],
            lr=2e-3,
        )

        first = None
        for _ in range(1000):
            optimizer.zero_grad(set_to_none=True)
            loss = ((weight.float() - target) ** 2).mean()
            loss.backward()
            optimizer.step()
            first = loss.item() if first is None else first

        self.assertLess(loss.item(), 0.7 * first)


if __name__ == "__main__":
    unittest.main()
