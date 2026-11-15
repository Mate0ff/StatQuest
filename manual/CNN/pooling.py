import numpy as np

class MaxPooling2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride

    def _forward(self, x):  # size (x,x,y)
        output_size = int(
            ((x.shape[1] - self.pool_size) / self.stride) + 1
        )  # Pooling output size
        output = np.zeros((output_size, output_size, x.shape[2]))
        for k in range(x.shape[-1]):
            i = 0
            for height in range(0, x.shape[1], self.stride):  # moving down
                if height + self.pool_size + 2 > x.shape[1]:
                    continue
                j = 0
                for width in range(0, x.shape[1], self.stride):  # moving right
                    if width + self.pool_size + 2 > x.shape[1]:
                        continue

                    channel_value = np.max(
                        x[
                            width : (width + self.pool_size),
                            height : (height + self.pool_size),
                            :,
                        ]
                    )  # vectorized channel multiplication
                    output[i, j, k] = channel_value
                    j += 1
                i += 1
        return output

    def _backward(self, gradient):
        pass
