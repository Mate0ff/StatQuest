import numpy as np


class Conv2D:
    def __init__(
        self, input_channels, num_filters=32, kernel_size=3, stride=1, padding=1
    ):
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self._init_parameters()

        self._init_parameters()

    def _init_parameters(self):
        self.weights = (
            np.random.randn(  # 32 kernels, 3 channels, every 3x3,
                self.num_filters,
                self.input_channels,
                self.kernel_size,
                self.kernel_size,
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
        print(layer_input.shape)
        fm_size = int(
            ((layer_input.shape[1] - self.kernel_size + 2 * self.padding) / self.stride)
            + 1
        )  # Feat map size
        feature_map = np.zeros(
            (self.num_filters, fm_size, fm_size)  # (filters, y,y)
        )  # Init empty feat map

        for k, kernel in enumerate(self.weights):  # Iterate over kernels
            i = 0
            for height in range(0, layer_input.shape[1], self.stride):  # moving down
                if height + self.kernel_size + 2 > layer_input.shape[1]:
                    continue
                j = 0
                for width in range(
                    0, layer_input.shape[1], self.stride
                ):  # moving right
                    if width + self.kernel_size + 2 > layer_input.shape[1]:
                        continue
                    channel_value = (
                        layer_input[
                            :,
                            width : (width + self.kernel_size),
                            height : (height + self.kernel_size),
                        ]
                        * kernel
                    )  # vectorized channel multiplication
                    sumed = (
                        np.sum(channel_value, axis=0) + self.bias[k]
                    )  # channel-wise sum of elements
                    fm_value = np.sum(sumed)  # final matrix sum
                    feature_map[k, i, j] = fm_value  # (k,y,y)
                    j += 1
                i += 1
        return feature_map  # (k, y, y)

    def _backward(self, input):
        pass

    def _update_weights(self, grad):
        pass
