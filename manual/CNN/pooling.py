import numpy as np


class MaxPooling2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride

    def _forward(self, x):  # size (k,x,x)
        """
        Input shape (k,x,x)
        """
        self.binary_mask = np.zeros(x.shape)
        output_size = int(
            ((x.shape[1] - self.pool_size) / self.stride) + 1
        )  # Pooling output size

        output = np.zeros((x.shape[0], output_size, output_size))
        i = 0
        for width in range(0, x.shape[1], self.stride):  # moving down
            if width + self.pool_size >= x.shape[1] + 1:
                continue
            j = 0
            for height in range(0, x.shape[1], self.stride):  # moving right
                if height + self.pool_size >= x.shape[1] + 1:
                    continue
                window = x[
                    :,
                    width : (width + self.pool_size),
                    height : (height + self.pool_size),
                ]  # (k,x,x)
                # get max positions in the kernels
                array2D = window.reshape(window.shape[0], -1)
                r, c = np.unravel_index(array2D.argmax(1), window.shape[1:])
                d = np.arange(window.shape[0])  # (k,)
                max_vals = window[d, r, c]  # (k,)
                self.binary_mask[  # TODO co jesli jeden pixel wygrywa pare razy ????????????
                    np.arange(x.shape[0]), r + i * self.stride, c + j * self.stride
                ] = 1
                # assign max values in all kernels
                output[:, i, j] = max_vals  # (k,)
                j += 1
            i += 1
        return output

    def _backward(self, grad):
        pass
