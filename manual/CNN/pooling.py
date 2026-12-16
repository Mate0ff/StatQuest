import numpy as np


class MaxPooling2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride

        self.max_positions = list()

    def _forward(self, x):  # size (k,x,x)
        """
        Input shape (k,x,x)
        """
        self.input_size = x.shape
        self.max_positions.clear()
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
                self.max_positions.append((r,c))
                # assign max values in all kernels
                output[:, i, j] = max_vals  # (k,)
                j += 1
            i += 1
        return output

    def _backward(self, grad):
        """
        Input shape (k,z,z)
        """
        grad = grad.transpose(1, 2, 0).reshape(-1, self.input_size[0])
        output = np.zeros((self.input_size[0], self.input_size[1], self.input_size[1]))
        i = 0
        for width in range(0, output.shape[1], self.stride):  # moving down
            if width + self.pool_size >= output.shape[1] + 1:
                continue
            for height in range(0, output.shape[1], self.stride):  # moving right
                if height + self.pool_size >= output.shape[1] + 1:
                    continue
                window = output[
                    :,
                    width : (width + self.pool_size),
                    height : (height + self.pool_size),
                ]  # (k,x,x)
                window[np.arange(window.shape[0]),self.max_positions[i][0],self.max_positions[i][1]] += grad[i]
                i += 1
        return output
