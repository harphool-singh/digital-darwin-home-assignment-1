"""Check the attention implementation against examples and PyTorch's reference."""

import unittest

import torch
from torch.nn import functional as F

from scratch import sdpa


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_scale_and_normalization(self):
        # The first key's dot product is 2. Scaling by sqrt(4) gives logits [1, 0].
        q = torch.tensor([[[[2., 0., 0., 0.]]]])
        k = torch.eye(4)[:2].reshape(1, 1, 2, 4)
        expected = torch.tensor([[[[0.7310586, 0.2689414, 0., 0.]]]])
        torch.testing.assert_close(sdpa(q, k, k), expected)

    def test_causal_prefix_means(self):
        q = torch.zeros(1, 1, 3, 1)
        v = torch.tensor([[[[2.], [6.], [7.]]]])
        expected = torch.tensor([[[[2.], [4.], [5.]]]])
        torch.testing.assert_close(sdpa(q, q, v, causal=True), expected)

    def test_cross_attention_with_different_lengths(self):
        q = torch.randn(2, 3, 4, 8)
        k = torch.randn(2, 3, 5, 8)
        v = torch.randn_like(k)
        mask = torch.tensor([[False, True, False, False, True],
                             [True, False, True, False, False]])
        for padding in (None, mask):
            with self.subTest(masked=padding is not None):
                # In the reference API True means a key is visible.
                visible = None if padding is None else ~padding[:, None, None, :]
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
                actual = sdpa(q, k, v, key_padding_mask=padding)
                self.assertEqual(actual.shape, q.shape)
                torch.testing.assert_close(actual, expected)

    def test_causal_and_padding_all_masked_rows(self):
        q = torch.zeros(2, 1, 3, 1)
        v = torch.tensor([[[[100.], [2.], [4.]]], [[[7.], [8.], [9.]]]])
        mask = torch.tensor([[True, False, False], [True, True, True]])
        expected = torch.tensor([[[[0.], [2.], [3.]]], [[[0.], [0.], [0.]]]])
        torch.testing.assert_close(sdpa(q, q, v, True, mask), expected)

    def test_gradients(self):
        inputs = [torch.randn(2, 2, 4, 3, dtype=torch.float64, requires_grad=True)
                  for _ in range(3)]
        padding = torch.tensor([[False, True, False, False], [True, True, True, True]])
        out = sdpa(*inputs, causal=True, key_padding_mask=padding)
        expected = F.scaled_dot_product_attention(
            *(x[:1] for x in inputs),
            attn_mask=torch.ones(4, 4, dtype=torch.bool).tril() & ~padding[0],
        )
        torch.testing.assert_close(out[:1], expected)
        grads = torch.autograd.grad(out.square().sum(), inputs)
        reference = torch.autograd.grad(expected.square().sum(), inputs)
        for actual, target in zip(grads, reference):
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, target)

    def test_large_half_precision_scores(self):
        q = torch.full((1, 1, 2, 4), 500., dtype=torch.float16)
        v = torch.arange(8, dtype=torch.float16).reshape_as(q)
        result = sdpa(q, q, v)
        torch.testing.assert_close(result, v.mean(dim=2, keepdim=True).expand_as(v))


if __name__ == "__main__":
    unittest.main()
