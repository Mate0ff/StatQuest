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
        for width in range(0, bound, self.stride):  # moving down
            if width + self.pool_size >= bound + 1:
                continue
            j = 0
            for height in range(0, bound, self.stride):  # moving right
                if height + self.pool_size >= bound + 1:
                    continue
                window = x[
                    :,
                    :,
                    width : (width + self.pool_size),
                    height : (height + self.pool_size),
                ]  # (b,f,s,s)

                # get max positions
                array3D = window.reshape(window.shape[0], window.shape[1], -1)
                r, c = np.unravel_index(array3D.argmax(2), window.shape[2:])  # (b,f)

                b = np.arange(array3D.shape[0])  # (b,)
                b = np.expand_dims(b, axis=1)  # (b,1)
                b = np.repeat(b, x.shape[1], axis=1)  # (b,f)

                d = np.arange(array3D.shape[1])  # (f,)
                d = np.expand_dims(d, axis=0)  # (1,f)
                d = np.repeat(d, array3D.shape[0], axis=0)  # (b,f)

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
        grad = grad.transpose(-1, -2, 0, 1).reshape(
            -1, self.input_size[0], self.input_size[1]
        )  # (o*o,b,f) #
        output = np.zeros(self.input_size)  # size (b, f, x, x)
        bound = output.shape[-1]
        i = 0
        for width in range(0, bound, self.stride):  # moving down
            if width + self.pool_size >= bound + 1:
                continue
            for height in range(0, bound, self.stride):  # moving right
                if height + self.pool_size >= bound + 1:
                    continue

                window = output[
                    :,
                    :,
                    width : (width + self.pool_size),
                    height : (height + self.pool_size),
                ]  # (b,f,w,w)

                b = np.arange(window.shape[0])  # (b,)
                b = np.expand_dims(b, axis=1)  # (b,1)
                b = np.repeat(b, window.shape[1], axis=1)  # (b,f)

                d = np.arange(window.shape[1])  # (f,)
                d = np.expand_dims(d, axis=0)  # (1,f)
                d = np.repeat(d, window.shape[0], axis=0)  # (b,f)

                window[
                    b,  # batch vectorized
                    d,  # filter vectorized
                    self.max_positions[i][0],  # i-th window, row index
                    self.max_positions[i][1],  # i-th window, col index
                ] += grad[i]

                i += 1
        return output  # (b, f, x, x)
