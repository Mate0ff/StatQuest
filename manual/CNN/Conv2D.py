import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv2D:
    def __init__(
        self, input_channels, num_filters=32, filter_size=3, stride=1, padding=1
    ):
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.stride = stride
        self.padding = padding

        self._init_parameters()

    def _init_parameters(self):
        self.weights = (
            np.random.randn(  # F filters, C channels, FILTER_W, FILTER_H
                self.num_filters,
                self.input_channels,
                self.filter_size,
                self.filter_size,
            )
            * 0.01
        )
        self.bias = np.zeros((1, self.num_filters))  # (1, F)

    def _forward(self, input):
        """Input (B, C, X, X)"""
        layer_input = np.pad(
            input,
            pad_width=(
                (0, 0),
                (0, 0),
                (self.padding, self.padding),
                (self.padding, self.padding),
            ),
            mode="constant",
            constant_values=0,
        )  # Pad (B, C, X+pad, X+pad)
        self.x_shape = layer_input.shape
        windows = sliding_window_view(
            layer_input, (self.filter_size, self.filter_size), axis=(2, 3)
        )  # get all possible kernel_size X kernel_size windows from last two axis
        windows = windows[
            :,  # batch
            :,  # channel
            :: self.stride,  # row of windows (out_w)
            :: self.stride,  # col of windows  (out_h)
            :,  # row of element
            :,  # col of element
        ]
        # Transform input window into im2col format
        B, C, W_OUT, H_OUT, FILTER_W, FILTER_H = windows.shape
        windows = windows.transpose((0, 2, 3, 1, 4, 5))  # im2col dim order
        windows = windows.reshape(B * W_OUT * H_OUT, C * FILTER_W * FILTER_H)  # im2col
        self.input_im2col = windows  # save for backward

        # Transform weights into im2col format
        F = self.weights.shape[0]
        window_weights = self.weights.transpose(1, 2, 3, 0)  # im2col dim order
        window_weights = window_weights.reshape(C * FILTER_W * FILTER_H, F)  # im2col

        # GEMM
        feature_map = windows @ window_weights  # (B * W_OUT * H_OUT, F)
        feature_map += self.bias  # ... + (1, F)
        # Return to desired feat map dims
        feature_map = feature_map.reshape(B, W_OUT, H_OUT, F).transpose(
            0, 3, 1, 2
        )  # (B, F, W_OUT, H_OUT)
        return feature_map  # (B, F, W_OUT, H_OUT)

    def _backward(self, grad):
        """Grad size (B, F, W_OUT, H_OUT)"""

        B, F, W_OUT, H_OUT = grad.shape
        C = self.weights.shape[1]
        FILTER_W = self.weights.shape[2]
        FILTER_H = self.weights.shape[3]

        grad = grad.transpose(0, 2, 3, 1)
        grad = grad.reshape(B * W_OUT * H_OUT, F)

        dw_col = self.input_im2col.T @ grad
        self.dw = dw_col.T.reshape(F, C, FILTER_W, FILTER_H)
        self.db = grad.sum(axis=0, keepdims=True)  # (1, F)

        weights = self.weights.transpose(1, 2, 3, 0)  # (C, FILTER_W, FILTER_H, F)
        weights = weights.reshape(C * FILTER_W * FILTER_H, F)  # im2col
        dX = grad @ weights.T
        dX = dX.reshape(self.x_shape)  # (B, C, X, X)

        # remove padded rows and columns only for quadratic input size
        upper_bound = dX.shape[-1] - self.padding
        dX = dX[:, :, self.padding : upper_bound, self.padding : upper_bound]
        return dX
