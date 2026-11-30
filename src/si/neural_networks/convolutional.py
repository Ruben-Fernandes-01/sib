import copy
from typing import Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from si.neural_networks.layers import Layer
from si.neural_networks.optimizers import Optimizer


# ----------------------------------------------------------------------------------------------
# helper functions (already implemented)
# ----------------------------------------------------------------------------------------------

def compute_padding(input_size: int, kernel_size: int, stride: int, padding: Union[str, int]) -> Tuple[int, int]:
    """
    Compute how many zeros to add before and after one spatial dimension.

    Parameters
    ----------
    input_size: int
        The height or the width of the input.
    kernel_size: int
        The size of the kernel (or pooling window).
    stride: int
        The step between two windows.
    padding: str or int
        'valid' (no padding), 'same' (output size = ceil(input_size / stride)) or an integer.

    Returns
    -------
    Tuple[int, int]
        The number of zeros before and after.
    """
    if padding == 'valid':
        return 0, 0
    if padding == 'same':
        output_size = int(np.ceil(input_size / stride))
        total = max((output_size - 1) * stride + kernel_size - input_size, 0)
        return total // 2, total - total // 2
    if isinstance(padding, int) and padding >= 0:
        return padding, padding
    raise ValueError("padding must be 'valid', 'same' or a non-negative integer")


def output_size(input_size: int, kernel_size: int, stride: int, pad: Tuple[int, int]) -> int:
    """Number of window positions along one dimension: (n + p_before + p_after - k) // s + 1."""
    return (input_size + pad[0] + pad[1] - kernel_size) // stride + 1


def extract_patches(X: np.ndarray, kernel_size: int, stride: int) -> np.ndarray:
    """
    Extract all the (kernel_size x kernel_size) windows of a batch of images.

    Parameters
    ----------
    X: numpy.ndarray
        Input of shape (n_examples, height, width, channels), already padded.

    Returns
    -------
    numpy.ndarray
        Patches of shape (n_examples, out_height, out_width, kernel_size, kernel_size, channels).
        This is a view: no data is copied.
    """
    # sliding_window_view puts the window dimensions at the end: (n, H', W', C, k, k)
    windows = sliding_window_view(X, (kernel_size, kernel_size), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]
    return windows.transpose(0, 1, 2, 4, 5, 3)


# ----------------------------------------------------------------------------------------------
# layers
# ----------------------------------------------------------------------------------------------

class Conv2D(Layer):
    """
    2D convolutional layer. Inputs and outputs are 4D tensors (n_examples, height, width, channels).
    """

    def __init__(self, n_filters: int, kernel_size: int = 3, stride: int = 1,
                 padding: Union[str, int] = 'valid', input_shape: tuple = None):
        """
        Initialize the convolutional layer.

        Parameters
        ----------
        n_filters: int
            The number of filters (kernels) = depth of the output.
        kernel_size: int
            The height and width of each kernel.
        stride: int
            The step between two consecutive windows.
        padding: str or int
            'valid', 'same' or the number of zeros to add on each side.
        input_shape: tuple
            The shape of one example (height, width, channels). Only needed for the first layer.
        """
        super().__init__()
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self._input_shape = input_shape

        # estimated parameters
        self.weights = None   # (kernel_size, kernel_size, in_channels, n_filters)
        self.biases = None    # (1, n_filters)
        self.w_opt = None
        self.b_opt = None

        # cached for the backward propagation
        self.input = None
        self.patches = None

    def _paddings(self):
        """Return the padding of the height and of the width: ((before, after), (before, after))."""
        h, w, _ = self.input_shape()
        pad_h = compute_padding(h, self.kernel_size, self.stride, self.padding)
        pad_w = compute_padding(w, self.kernel_size, self.stride, self.padding)
        return pad_h, pad_w

    def initialize(self, optimizer: Optimizer) -> 'Conv2D':
        """
        Initialize the kernels and the biases.

        Algorithm
        ---------
        1. in_channels is the last dimension of the input shape;
        2. weights: np.random.randn(k, k, in_channels, n_filters) * sqrt(2 / (k * k * in_channels))  (He initialization);
        3. biases: zeros with shape (1, n_filters);
        4. w_opt and b_opt: one deep copy of the optimizer each.

        Returns
        -------
        Conv2D
            The layer itself.
        """
        in_channels = self.input_shape()[-1]
        k = self.kernel_size
        # He initialization
        self.weights = np.random.randn(k, k, in_channels, self.n_filters) * np.sqrt(2 / (k * k * in_channels))
        self.biases = np.zeros((1, self.n_filters))
        self.w_opt = copy.deepcopy(optimizer)
        self.b_opt = copy.deepcopy(optimizer)
        return self

    def parameters(self) -> int:
        """Number of learnable parameters (weights + biases)."""
        return int(np.prod(self.weights.shape) + np.prod(self.biases.shape))

    def output_shape(self) -> tuple:
        """
        Shape of the output of one example: (out_height, out_width, n_filters).
        Hint: use self._paddings() and output_size().
        """
        h, w, _ = self.input_shape()
        pad_h, pad_w = self._paddings()
        return (output_size(h, self.kernel_size, self.stride, pad_h),
                output_size(w, self.kernel_size, self.stride, pad_w),
                self.n_filters)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        """
        Convolve the kernels over the input.

        Algorithm
        ---------
        1. save the input in self.input;
        2. pad the input with zeros (np.pad) using self._paddings() (do not pad the 1st and last axes);
        3. extract the windows with extract_patches and save them in self.patches -> (n, oh, ow, k, k, c);
        4. reshape the windows to a 2D matrix with one row per window -> (n * oh * ow, k * k * c);
        5. reshape the weights to (k * k * c, n_filters), multiply and add the biases;
        6. reshape the result to (n, oh, ow, n_filters).

        Parameters
        ----------
        input: numpy.ndarray
            Shape (n_examples, height, width, channels).

        Returns
        -------
        numpy.ndarray
            Shape (n_examples, out_height, out_width, n_filters).
        """
        # 1. save the input
        self.input = input
        # 2. pad with zeros (only the height and the width)
        pad_h, pad_w = self._paddings()
        padded = np.pad(input, ((0, 0), pad_h, pad_w, (0, 0)))
        # 3. all the k x k windows -> (n, oh, ow, k, k, c)
        self.patches = extract_patches(padded, self.kernel_size, self.stride)
        n, oh, ow = self.patches.shape[:3]
        # 4. one row per window -> (n * oh * ow, k * k * c)
        windows = self.patches.reshape(n * oh * ow, -1)
        # 5. one matrix product for the whole convolution, plus the biases
        kernels = self.weights.reshape(-1, self.n_filters)
        output = windows @ kernels + self.biases
        # 6. back to 4D -> (n, oh, ow, n_filters)
        return output.reshape(n, oh, ow, self.n_filters)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        Compute the gradients, update the kernels and biases, and return the error of the input.

        Algorithm
        ---------
        1. reshape output_error to E with shape (n * oh * ow, n_filters);
        2. weights_error = windows.T @ E, reshaped to the shape of the weights;
        3. bias_error = sum of E over the rows (keepdims=True);
        4. windows_error = E @ kernels.T, reshaped to (n, oh, ow, k, k, c);
        5. col2im: create a zero array with the padded input shape and, for every (i, j) in the kernel,
           add windows_error[:, :, :, i, j, :] to input_error[:, i:i + s*oh:s, j:j + s*ow:s, :];
        6. remove the padding;
        7. update the weights and the biases with w_opt and b_opt;
        8. return the input error.

        Parameters
        ----------
        output_error: numpy.ndarray
            dE/dY, shape (n_examples, out_height, out_width, n_filters).

        Returns
        -------
        numpy.ndarray
            dE/dX, shape (n_examples, height, width, channels).
        """
        n, oh, ow, _ = output_error.shape
        k, s = self.kernel_size, self.stride
        # 1. dE/dY as a matrix: one row per window
        E = output_error.reshape(n * oh * ow, self.n_filters)
        windows = self.patches.reshape(n * oh * ow, -1)
        kernels = self.weights.reshape(-1, self.n_filters)

        # 2. gradient of the kernels and 3. of the biases
        weights_error = (windows.T @ E).reshape(self.weights.shape)
        bias_error = np.sum(E, axis=0, keepdims=True)

        # 4. error of every window (computed BEFORE updating the weights)
        windows_error = (E @ kernels.T).reshape(self.patches.shape)

        # 5. col2im: a pixel that belongs to several windows receives the sum
        pad_h, pad_w = self._paddings()
        padded_shape = (n, self.input.shape[1] + sum(pad_h), self.input.shape[2] + sum(pad_w), self.input.shape[3])
        input_error = np.zeros(padded_shape)
        for i in range(k):
            for j in range(k):
                input_error[:, i:i + s * oh:s, j:j + s * ow:s, :] += windows_error[:, :, :, i, j, :]

        # 6. remove the padding
        input_error = input_error[:, pad_h[0]:padded_shape[1] - pad_h[1], pad_w[0]:padded_shape[2] - pad_w[1], :]

        # 7. update the kernels and the biases
        self.weights = self.w_opt.update(self.weights, weights_error)
        self.biases = self.b_opt.update(self.biases, bias_error)

        # 8. error of the input
        return input_error


class Flatten(Layer):
    """
    Reshape (n_examples, height, width, channels) into (n_examples, height * width * channels),
    so that a DenseLayer can follow the convolutional part.
    """

    def __init__(self, input_shape: tuple = None):
        super().__init__()
        self._input_shape = input_shape
        self.input = None

    def parameters(self) -> int:
        return 0

    def output_shape(self) -> tuple:
        """(height * width * channels,)"""
        return (int(np.prod(self.input_shape())),)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        """Reshape to (n_examples, height * width * channels)."""
        self.input = input
        return input.reshape(input.shape[0], -1)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """Reshape the error back to (n_examples, height, width, channels)."""
        return output_error.reshape(self.input.shape)


class MaxPooling2D(Layer):
    """
    2D max pooling layer. Inputs and outputs are 4D tensors (n_examples, height, width, channels).
    It has no learnable parameters.
    """

    def __init__(self, pool_size: int = 2, stride: int = None, input_shape: tuple = None):
        """
        Initialize the pooling layer.

        Parameters
        ----------
        pool_size: int
            The height and width of the pooling window.
        stride: int
            The step between two windows (default: pool_size).
        input_shape: tuple
            The shape of one example (height, width, channels). Only needed for the first layer.
        """
        super().__init__()
        self.pool_size = pool_size
        self.stride = pool_size if stride is None else stride
        self._input_shape = input_shape

        # cached for the backward propagation
        self.input = None
        self.argmax = None

    def parameters(self) -> int:
        return 0

    def output_shape(self) -> tuple:
        """((h - p) // s + 1, (w - p) // s + 1, c)"""
        h, w, c = self.input_shape()
        return ((h - self.pool_size) // self.stride + 1,
                (w - self.pool_size) // self.stride + 1,
                c)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        """
        Keep the maximum of every window, per channel, and remember where it was.

        Algorithm
        ---------
        1. save the input;
        2. extract the windows with extract_patches -> (n, oh, ow, p, p, c);
        3. flatten each window to p * p values -> (n, oh, ow, p * p, c);
        4. the position of the maximum (argmax) is saved for the backward;
        5. the output is the maximum of each window -> (n, oh, ow, c).
        """
        self.input = input
        patches = extract_patches(input, self.pool_size, self.stride)
        n, oh, ow, _, _, c = patches.shape
        windows = patches.reshape(n, oh, ow, self.pool_size * self.pool_size, c)
        self.argmax = np.argmax(windows, axis=3)
        return np.take_along_axis(windows, self.argmax[:, :, :, None, :], axis=3)[:, :, :, 0, :]

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        The error of each output goes only to the pixel that was the maximum of its window;
        the other pixels receive 0. A pixel that was the maximum of several windows receives the sum.
        """
        p, s = self.pool_size, self.stride
        _, oh, ow, _ = output_error.shape
        input_error = np.zeros(self.input.shape)
        for idx in range(p * p):
            i, j = divmod(idx, p)
            input_error[:, i:i + s * oh:s, j:j + s * ow:s, :] += output_error * (self.argmax == idx)
        return input_error
