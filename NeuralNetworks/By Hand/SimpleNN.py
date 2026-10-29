import numpy as np

class SimpleNN():
    def __init__(self, input_size: int, 
                       hidden_layer: list, 
                       output_size: int = 1, 
                       learning_rate: float = 0.001,
                       hidden_activation: str = "ReLu",
                       output_Activation: str = "ReLu",
                       loss_function: str = "mape"):
        self.input_size = input_size
        self.hidden_layer = hidden_layer
        self.output_size = output_size
        self.learning_rate = learning_rate

        self.layers = [input_size, *hidden_layer, output_size]
        self.CACHE = dict()
        self._init_parameters()

        self.hidden_activation = hidden_activation
        self.output_Activation = output_Activation
        self.loss_function = loss_function

    def _init_parameters(self):
        self.parameters = dict()
        for i in range(1, len(self.layers)):
            self.parameters[f'w{i}'] = np.random.rand(self.layers[i-1], self.layers[i])
            self.parameters[f'b{i}'] = np.zeros((1, self.layers[i]))
        return

    def _forward_pass(self, X):
        self.CACHE[f'a0'] = X
        for i in range(1,len(self.layers)):
            self.CACHE[f'z{i}'] = self.CACHE[f'a{i-1}'] @ self.parameters[f'w{i}'] + self.parameters[f'b{i}']
            self.CACHE[f'a{i}'] = self._relu(self.CACHE[f'z{i}'])
        return self.CACHE[f'a{len(self.layers)-1}']

    # TODO Wiecej felxibility do loss function 
    def _loss_function(self, y_true, y_pred, eps = 0.001, derivative = False):
        if not derivative:
            return np.mean(np.abs((y_pred - y_true) / (y_true + eps))) * 100.0
        else:
            return (100.0 / len(y_true) * np.sign(y_pred - y_true) / np.abs(y_true))

    # TODO derative, double check
    def _loss_soft_max(self, y_raw):
        y_pred = np.exp(y_raw) / np.sum(np.exp(y_raw))
        return y_pred

    def _relu(self, z, derivative = False):
        if not derivative:
            return np.where(z > 0, z, 0)
        else:
            return np.where(z > 0, 1, 0)

    # TODO derivative, double check
    def _cross_entropy(self, y_pred, y_true):
        loss = np.sum(-y_true * np.log(y_pred))
        return loss

    def _back_prop(self, y_true, y_pred):
        for i in reversed(range(1,len(self.layers))):
            if i == (len(self.layers)-1):
                self.CACHE[f'da{i}'] = self._loss_function(y_true, y_pred, derivative=True)
            else:
                self.CACHE[f'da{i}'] = self.CACHE[f'dz{i+1}'] @ self.parameters[f'w{i+1}'].T
            self.CACHE[f'dz{i}'] = self._relu(self.CACHE[f'z{i}'], derivative=True) * self.CACHE[f'da{i}']
            self.CACHE[f'dw{i}'] = self.CACHE[f'a{i-1}'].T @ self.CACHE[f'dz{i}']
            self.CACHE[f'db{i}'] = np.sum(self.CACHE[f'dz{i}'], axis=0, keepdims=True)
        return

    def _update_params(self):
        for i in range(1,len(self.layers)):
            self.parameters[f'w{i}'] -= self.learning_rate * self.CACHE[f'dw{i}']
            self.parameters[f'b{i}'] -= self.learning_rate * self.CACHE[f'db{i}']
        return

    def train(self, X, Y, epochs=100, batch_size=32):
        assert X.shape[0] == Y.shape[0], "X and Y have different num of observations"
        assert Y.shape[1] == 1, "Y has more than 1 column"

        n_samples = X.shape[0]

        for e in range(epochs):

            # przemieszanie obserwacji
            indicies = np.random.permutation(n_samples)
            X_shuffled = X[indicies]
            Y_shuffled= Y[indicies]

            epoch_loss = 0.0

            for start in range(0, n_samples, batch_size):

                end = start + batch_size
                x_batch = X_shuffled[start:end]
                y_batch = Y_shuffled[start:end]

                y_pred = self._forward_pass(x_batch)
                b_loss = self._loss_function(y_batch, y_pred)
                self._back_prop(y_batch, y_pred)
                self._update_params()

                # strata wazona batchem
                epoch_loss += b_loss * len(x_batch)
        # średnia strata na epoke
        epoch_loss /= n_samples
        print(f"{e + 1}/{epochs} Loss: {epoch_loss:.4f}")



np.random.seed(42)

X = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 1.0, 4.0],
    [3.0, 2.0, 1.0],
    [4.0, 3.0, 2.0],
    [5.0, 1.0, 3.0],
    [6.0, 4.0, 2.0],
    [7.0, 3.0, 5.0],
    [8.0, 2.0, 4.0],
    [9.0, 5.0, 1.0],
    [10.0, 4.0, 3.0],
    [11.0, 3.0, 6.0],
    [12.0, 5.0, 2.0],
])

Y = (
    3 * X[:, 0:1]
    + 2 * X[:, 1:2]
    - X[:, 2:3]
    + 5
)

sn = SimpleNN(3, [5,3], 1)
sn.train(X, Y, epochs=20, batch_size=3)

# 1 SHARED UTILS plik
# 2 Regression NN oraz Classification NN