import unittest

import jax
import jax.numpy as jnp

from jax_rtrl.models.feedforward import MLPCell
from jax_rtrl.models.seq_models import FAMultiLayerRNN
from jax_rtrl.models.cells.ctrnn import CTRNNCell, OnlineCTRNNCell


class TestFAMultiLayerRNNTypes(unittest.TestCase):
    def setUp(self):
        self.x = jnp.ones((4,))
        self.sizes = [7, 6, 5]

    def _init_model(self, fa_type: str, rnn_cls=MLPCell):
        model = FAMultiLayerRNN(sizes=self.sizes, rnn_cls=rnn_cls, fa_type=fa_type)
        variables = model.init(jax.random.PRNGKey(0), None, self.x)
        return model, variables

    def test_bp_does_not_create_feedback_variables(self):
        model, variables = self._init_model("bp")

        self.assertIn("params", variables)
        self.assertNotIn("falign", variables)

        carry = model.apply(
            variables,
            jax.random.PRNGKey(1),
            self.x.shape,
            method=model.initialize_carry,
        )
        _, y = model.apply(variables, carry, self.x)
        self.assertEqual(y.shape, (self.sizes[-1],))

    def test_dfa_creates_expected_feedback_shapes(self):
        _, variables = self._init_model("dfa")

        self.assertIn("falign", variables)
        self.assertEqual(variables["falign"]["B0"].shape, (4, 5))
        self.assertEqual(variables["falign"]["B1"].shape, (7, 5))
        self.assertEqual(variables["falign"]["B2"].shape, (6, 5))

    def test_mlp_cells_are_nonlinear(self):
        """Protects against stacked MLP cells skipping the activation, which makes them linear."""
        y = jnp.arange(4.0)
        for activate_output in (True, False):
            model = FAMultiLayerRNN(
                sizes=self.sizes,
                rnn_cls=MLPCell,
                rnn_kwargs={"activate_output": activate_output},
            )
            variables = model.init(jax.random.PRNGKey(0), None, self.x)
            carry = model.apply(
                variables,
                jax.random.PRNGKey(1),
                self.x.shape,
                method=model.initialize_carry,
            )

            def f(x):
                return model.apply(variables, carry, x)[1]

            # Vanishes iff f is affine
            second_difference = f(self.x + y) - f(self.x) - f(y) + f(0 * y)
            is_affine = bool(jnp.allclose(second_difference, 0.0, atol=1e-5))
            self.assertEqual(is_affine, not activate_output)

    def test_unknown_fa_type_raises(self):
        model = FAMultiLayerRNN(sizes=self.sizes, rnn_cls=MLPCell, fa_type="invalid")
        with self.assertRaisesRegex(ValueError, "unknown fa_type: invalid"):
            model.init(jax.random.PRNGKey(0), None, self.x)

    def _check_grads(self, grads, fa_type):
        grad_norms = [jnp.linalg.norm(g) for g in jax.tree.leaves(grads["params"])]
        self.assertTrue(all(jnp.isfinite(g) for g in grad_norms))
        self.assertTrue(any(g > 0 for g in grad_norms))

        if fa_type == "dfa":
            for g in jax.tree.leaves(grads["falign"]):
                self.assertTrue(jnp.allclose(g, 0.0))

    def test_gradients_compute_for_all_fa_types_offline(self):
        grad_sizes = [5, 5, 5]
        rnn_types = [MLPCell, CTRNNCell]
        for rnn_cls in rnn_types:
            for fa_type in ("bp", "fa", "dfa"):
                with self.subTest(fa_type=fa_type, rnn_cls=rnn_cls.__name__):
                    model = FAMultiLayerRNN(
                        sizes=grad_sizes,
                        rnn_cls=rnn_cls,
                        fa_type=fa_type,
                    )
                    variables = model.init(jax.random.PRNGKey(0), None, self.x)
                    carry = model.apply(
                        variables,
                        jax.random.PRNGKey(1),
                        self.x.shape,
                        method=model.initialize_carry,
                    )

                    def loss_fn(v):
                        _, y = model.apply(v, carry, self.x)
                        return jnp.sum(y**2)

                    grads = jax.grad(loss_fn)(variables)
                    self._check_grads(grads, fa_type)

    def test_gradients_compute_for_all_fa_types_online(self):
        grad_sizes = [5, 5, 5]
        rnn_types = [(OnlineCTRNNCell, {"plasticity": "rflo"})]
        for rnn_cls, rnn_kwargs in rnn_types:
            for fa_type in ("bp", "fa", "dfa"):
                with self.subTest(
                    fa_type=fa_type, rnn_cls=rnn_cls.__name__, rnn_kwargs=rnn_kwargs
                ):
                    model = FAMultiLayerRNN(
                        sizes=grad_sizes,
                        rnn_cls=rnn_cls,
                        rnn_kwargs=rnn_kwargs,
                        fa_type=fa_type,
                    )
                    variables = model.init(jax.random.PRNGKey(0), None, self.x)
                    carry = model.apply(
                        variables,
                        jax.random.PRNGKey(1),
                        self.x.shape,
                        method=model.initialize_carry,
                    )

                    def loss_fn(v):
                        _, y = model.apply(v, carry, self.x)
                        return jnp.sum(y**2)

                    grads = jax.grad(loss_fn)(variables)
                    self._check_grads(grads, fa_type)


if __name__ == "__main__":
    unittest.main()
