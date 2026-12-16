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
            np.random.randn(  # 32 kernels, 3 channels, every filter 3x3,
                self.num_filters,
                self.input_channels,
                self.filter_size,
                self.filter_size,
            )
            * 0.01
        )
        self.bias = np.zeros((self.num_filters, 1))

    def _forward(self, input):  # input (c,x,x)
        layer_input = np.pad(
            input,
            pad_width=(
                (0, 0),
                (self.padding, self.padding),
                (self.padding, self.padding),
            ),
            mode="constant",
            constant_values=0,
        )  # Pad
        fm_size = int(
            ((layer_input.shape[1] - self.filter_size + 2 * self.padding) / self.stride)
            + 1
        )  # Feat map size
        feature_map = np.zeros(
            (self.num_filters, fm_size, fm_size)  # (filters, y,y)
        )  # Init empty feat map
        i = 0
        for width in range(0, layer_input.shape[1], self.stride):  # moving down
            if width + self.filter_size >= layer_input.shape[1] + 1:
                continue
            j = 0
            for height in range(
                0, layer_input.shape[1], self.stride
            ):  # moving right
                if height + self.filter_size >= layer_input.shape[1] + 1:
                    continue

                channel_value = (
                    layer_input[
                        :,
                        width : (width + self.filter_size),
                        height : (height + self.filter_size),
                    ]
                    * self.weights
                )  # vectorized channel multiplication (k, c, x, x)

                sumed = np.sum(channel_value, axis=1) # vectorized sum of elements (k, x, x)
                fm_value = np.sum(sumed, axis=(1,2)).reshape(self.num_filters, -1) + self.bias  # final matrix sum (k,1)

                feature_map[:, i, j] = fm_value.ravel()  # (k,)
                j += 1
            i += 1
        return feature_map  # (k, y, y)

    def _backward(self, input):
        pass

    def _update_weights(self, grad):
        pass
