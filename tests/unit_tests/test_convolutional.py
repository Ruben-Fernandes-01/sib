import unittest

import numpy as np

from si.neural_networks.convolutional import Conv2D, MaxPooling2D, Flatten, compute_padding
from si.neural_networks.optimizers import Optimizer


class RecordGradient(Optimizer):
    """Optimizer that does not change the weights; it only keeps the last gradient."""

    def __init__(self):
        super().__init__(learning_rate=0.0)
        self.grad = None

    def update(self, w, grad_loss_w):
        self.grad = grad_loss_w
        return w


def numerical_gradient(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + eps
        plus = f()
        x[idx] = old - eps
        minus = f()
        x[idx] = old
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


class TestConv2D(unittest.TestCase):

    def test_example_from_the_slides(self):
        image = np.array([[3, 0, 1, 2, 7, 4],
                          [1, 5, 8, 9, 3, 1],
                          [2, 7, 2, 5, 1, 3],
                          [0, 1, 3, 1, 7, 8],
                          [4, 2, 1, 6, 2, 8],
                          [2, 4, 5, 2, 3, 9]], dtype=float)
        expected = np.array([[-5, -4, 0, 8],
                             [-10, -2, 2, 3],
                             [0, -2, -4, -7],
                             [-3, -2, -3, -16]], dtype=float)
        conv = Conv2D(n_filters=1, kernel_size=3, input_shape=(6, 6, 1)).initialize(RecordGradient())
        conv.weights = np.array([[1, 0, -1]] * 3, dtype=float).reshape(3, 3, 1, 1)
        output = conv.forward_propagation(image.reshape(1, 6, 6, 1), training=False)
        np.testing.assert_allclose(output[0, :, :, 0], expected)

    def test_output_shapes(self):
        X = np.random.rand(2, 7, 7, 3)
        for padding, stride, expected in [('valid', 1, (5, 5, 4)), ('same', 1, (7, 7, 4)),
                                          ('valid', 2, (3, 3, 4)), ('same', 2, (4, 4, 4)), (1, 1, (7, 7, 4))]:
            conv = Conv2D(4, 3, stride=stride, padding=padding, input_shape=(7, 7, 3)).initialize(RecordGradient())
            self.assertEqual(conv.output_shape(), expected)
            self.assertEqual(conv.forward_propagation(X, training=False).shape, (2,) + expected)
        self.assertEqual(conv.parameters(), 3 * 3 * 3 * 4 + 4)

    def test_gradients(self):
        np.random.seed(0)
        for padding, stride in [('valid', 1), ('same', 1), ('same', 2)]:
            X = np.random.randn(2, 6, 5, 2)
            conv = Conv2D(3, 3, stride=stride, padding=padding, input_shape=(6, 5, 2)).initialize(RecordGradient())
            R = np.random.randn(2, *conv.output_shape())          # loss = sum(output * R) -> dE/dY = R

            conv.forward_propagation(X, training=True)
            input_error = conv.backward_propagation(R)

            loss = lambda: np.sum(conv.forward_propagation(X, training=False) * R)
            np.testing.assert_allclose(input_error, numerical_gradient(loss, X), atol=1e-5)
            np.testing.assert_allclose(conv.w_opt.grad, numerical_gradient(loss, conv.weights), atol=1e-5)
            np.testing.assert_allclose(conv.b_opt.grad, numerical_gradient(loss, conv.biases), atol=1e-5)

    def test_compute_padding(self):
        self.assertEqual(compute_padding(6, 3, 1, 'same'), (1, 1))
        self.assertEqual(compute_padding(6, 3, 1, 'valid'), (0, 0))
        self.assertEqual(compute_padding(6, 3, 1, 2), (2, 2))


class TestMaxPooling2D(unittest.TestCase):

    def test_example_from_the_slides(self):
        X = np.array([[1, 3, 2, 1],
                      [2, 9, 1, 1],
                      [1, 3, 2, 3],
                      [5, 6, 1, 2]], dtype=float).reshape(1, 4, 4, 1)
        pool = MaxPooling2D(2, input_shape=(4, 4, 1))
        output = pool.forward_propagation(X, training=False)
        np.testing.assert_allclose(output[0, :, :, 0], [[9, 2], [6, 3]])
        self.assertEqual(pool.output_shape(), (2, 2, 1))

    def test_gradients(self):
        np.random.seed(1)
        for size, stride in [(2, None), (3, 1), (2, 1)]:
            X = np.random.randn(2, 6, 6, 3)
            pool = MaxPooling2D(size, stride, input_shape=(6, 6, 3))
            R = np.random.randn(2, *pool.output_shape())
            pool.forward_propagation(X, training=True)
            input_error = pool.backward_propagation(R)
            loss = lambda: np.sum(pool.forward_propagation(X, training=False) * R)
            np.testing.assert_allclose(input_error, numerical_gradient(loss, X), atol=1e-5)


class TestFlatten(unittest.TestCase):

    def test_round_trip(self):
        X = np.random.rand(4, 3, 3, 2)
        flatten = Flatten(input_shape=(3, 3, 2))
        out = flatten.forward_propagation(X, training=False)
        self.assertEqual(out.shape, (4, 18))
        self.assertEqual(flatten.output_shape(), (18,))
        np.testing.assert_allclose(flatten.backward_propagation(out), X)


if __name__ == '__main__':
    unittest.main()
