import numpy as np


class MaxPooling2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride

        self.max_positions = list()

    def _forward(self, x):  # size (b, f, x, x)
        """
        Input shape (b, f, x, x)
        """
        self.input_size = x.shape
        self.max_positions.clear()
        bound = x.shape[-1]
        output_size = int(
            ((bound - self.pool_size) / self.stride) + 1
        )  # Pooling output size

        output = np.zeros(
            (x.shape[0], x.shape[1], output_size, output_size)
        )  # (b, f, o, o)

        i = 0
        for width in range(0, bound - self.pool_size + 1, self.stride):  # moving down
            j = 0
            for height in range(
                0, bound - self.pool_size + 1, self.stride
            ):  # moving right

                window = x[
                    :,
                    :,
                    width : (width + self.pool_size),
                    height : (height + self.pool_size),
                ]  # (b,f,s,s)

                # get max positions
                array3D = window.reshape(window.shape[0], window.shape[1], -1)
                max_indices = array3D.argmax(axis=2)
                r, c = np.unravel_index(max_indices, window.shape[2:])  # (b,f)

                b = np.arange(window.shape[0])[:, None]  # (b,1)
                d = np.arange(window.shape[1])[None, :]  # (1,f)

                max_vals = window[b, d, r, c]  # (b,f)
                self.max_positions.append((r, c))
                # assign max values
                output[:, :, i, j] = max_vals
                j += 1
            i += 1
        return output  # (b, f, o, o)

    def _backward(self, grad):
        """
        Grad shape (b, f, o, o)
        """

        output = np.zeros(self.input_size)  # size (b, f, x, x)
        b = np.arange(output.shape[0])[:, None]  # (b,1)
        f = np.arange(output.shape[1])[None, :]  # (1,f)

        bound = output.shape[-1]
        i = 0
        for width in range(0, bound - self.pool_size + 1, self.stride):  # moving down
            j = 0
            for height in range(
                0, bound - self.pool_size + 1, self.stride
            ):  # moving right

                r, c = self.max_positions[i * grad.shape[3] + j]

                window_grad = grad[:, :, i, j]

                output[
                    b,
                    f,
                    width + r,
                    height + c,
                ] += window_grad

                j += 1
            i += 1
        return output  # (b, f, x, x)
