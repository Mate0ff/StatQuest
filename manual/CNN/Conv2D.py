import numpy as np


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
            np.random.randn(  # f filters, c channels, every filter z by z,
                self.num_filters,
                self.input_channels,
                self.filter_size,
                self.filter_size,
            )
            * 0.01
        )
        self.bias = np.zeros((1, self.num_filters))

    def _forward(self, input):
        """Input (b, c, x, x)"""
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
        )  # Pad (b, c, x+pad, x+pad)

        self.input_shape = layer_input.shape
        self.layer_z = layer_input

        fm_size = int(
            ((input.shape[-1] - self.filter_size + 2 * self.padding) / self.stride) + 1
        )  # Feat map size
        feature_map = np.zeros(
            (self.input_shape[0], self.num_filters, fm_size, fm_size)  # (b,f,y,y)
        )  # Init empty feat map
        i = 0
        bound = layer_input.shape[-1]
        for width in range(0, bound, self.stride):  # moving down
            if width + self.filter_size >= bound + 1:
                continue
            j = 0
            for height in range(0, bound, self.stride):  # moving right
                if height + self.filter_size >= bound + 1:
                    continue

                channel_value = layer_input[
                    :,
                    :,
                    width : (width + self.filter_size),
                    height : (height + self.filter_size),
                ]  # (b, c, z, z)

                channel_value = np.expand_dims(channel_value, axis=1)  # (b, 1, c, z, z)
                channel_value = np.repeat(
                    channel_value, self.num_filters, axis=1
                )  # (b, f, c, z, z)
                channel_value = channel_value * self.weights  # (b, f, c, z, z)
                sumed = np.sum(
                    channel_value, axis=2
                )  # vectorized sum of elements (b, f, z, z)
                fm_value = (
                    np.sum(sumed, axis=(-1, -2)) + self.bias
                )  # sum (b,f) + bias (1, f)  final matrix sum (b, f)
                feature_map[:, :, i, j] = fm_value  # (b,f,1,1)
                j += 1
            i += 1
        return feature_map  # (b, f, y, y)

    def _backward(self, grad):
        """Grad size (b, c, x, x)"""
        self.db = np.sum(grad, axis=(0, -1, -2)).reshape(-1, self.num_filters)  # (1, f)
        self.dw = np.zeros(self.weights.shape)  # (f, c, w, w)
        dX = np.zeros(self.input_shape)  # (b, c, x, x)
        bound = self.input_shape[-1]
        i = 0
        for width in range(0, bound, self.stride):  # moving down
            if width + self.filter_size >= bound + 1:
                continue
            j = 0
            for height in range(0, bound, self.stride):  # moving right
                if height + self.filter_size >= bound + 1:
                    continue

                channel_value = np.expand_dims(
                    self.layer_z[
                        :,
                        :,
                        width : (width + self.filter_size),
                        height : (height + self.filter_size),
                    ],
                    axis=1,
                )  # (b, 1, c, z, z)

                channel_value = np.repeat(
                    channel_value, self.num_filters, axis=1
                )  # (b, f, c, z, z)
                # HAND MADE BROADCASTING
                window_grad = grad[:, :, i, j].reshape(
                    self.layer_z.shape[0], self.num_filters, -1
                )  # (b, f,1)
                window_grad = np.expand_dims(window_grad, axis=(-1, -2))  # (b, f,1,1,1)
                window_grad = np.repeat(
                    window_grad, self.input_channels, axis=-3
                )  # (b, f, c, 1, 1)
                window_grad = np.repeat(
                    window_grad, self.filter_size, axis=-2
                )  # (b, f, c, z, 1)
                window_grad = np.repeat(
                    window_grad, self.filter_size, axis=-1
                )  # (b, f, c, z, z)
                dX[
                    :,
                    :,
                    width : (width + self.filter_size),
                    height : (height + self.filter_size),
                ] += np.sum(
                    self.weights * window_grad, axis=1
                )  # vectorized element mult
                self.dw += np.sum(
                    channel_value * window_grad, axis=0
                )  # vectorized element mult and sum from batches
                j += 1
            i += 1
        # remove padded rows and columns
        upper_bound = dX.shape[-1] - self.padding
        dX = dX[:, :, self.padding : upper_bound, self.padding : upper_bound]
        return dX
