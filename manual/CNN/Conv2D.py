import numpy as np


class Conv2D:
    def __init__(self, input_channels, num_filters, kernel_size=3, stride=1, padding=1):
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def _init_parameters(self):
        self.weights = (
            np.random.randn(  # 32 kernels, every 3x3, 3 channels
                self.num_filters,
                self.kernel_size,
                self.kernel_size,
                self.input_channels,
            )
            * 0.01
        )
        self.bias = np.zeros((self.num_filters, 1))

    def _forward(self, input):
        layer_input = np.pad(
            input, (self.padding, self.padding), "constant", constant_values=0
        )  # Pad
        fm_size = int(
            ((layer_input.shape[1] - self.kernel_size + 2 * self.padding) / self.stride)
            + 1
        )  # Feat map size
        feature_map = np.zeros(
            (fm_size, fm_size, self.num_filters)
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
                            width : (width + self.kernel_size),
                            height : (height + self.kernel_size),
                            :,
                        ]
                        * kernel
                    )  # vectorized channel multiplication
                    sumed = (
                        np.sum(channel_value, axis=2) + self.bias[k]
                    )  # channel-wise sum of elements
                    fm_value = np.sum(sumed)  # final matrix sum
                    feature_map[i, j, k] = fm_value
                    j += 1
                i += 1
        return feature_map

    def _backward(self, input):
        pass

    def _update_weights(self, grad):
        pass
