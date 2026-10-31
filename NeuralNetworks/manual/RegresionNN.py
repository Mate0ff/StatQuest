import numpy as np


class RegressionNN:
    def __init__(
        self,
        input_size: int,
        hidden_layer: list,
        output_size: int = 1,
        learning_rate: float = 0.01,
        hidden_activation: str = "relu",
        loss_function: str = "mse",
        seed=42,
    ):
        self.input_size = input_size
        self.hidden_layer = hidden_layer
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.layers = [input_size, *hidden_layer, output_size]
        self.hidden_activation = hidden_activation
        self.loss_function = loss_function

        self.rng = np.random.default_rng(seed)
        self.CACHE = dict()
        self._init_parameters()

    def _init_parameters(self):
        """
        Weights and biases initialization
        """
        self.parameters = dict()
        for i in range(1, len(self.layers)):
            if self.hidden_activation == "relu":  # HE + ReLU
                self.parameters[f"w{i}"] = self.rng.standard_normal(
                    (self.layers[i - 1], self.layers[i])
                ) * np.sqrt(2 / self.layers[i - 1])
            else:
                self.parameters[f"w{i}"] = self.rng.standard_normal(
                    (self.layers[i - 1], self.layers[i])
                )
            self.parameters[f"b{i}"] = np.zeros((1, self.layers[i]))
        return

    def _forward_pass(self, X):
        """
        Forward pass algorithm (ReLU in hidden layers, linear output)
        """
        last = len(self.layers) - 1
        self.CACHE["a0"] = X
        for i in range(1, len(self.layers)):
            self.CACHE[f"z{i}"] = (
                self.CACHE[f"a{i-1}"] @ self.parameters[f"w{i}"]
                + self.parameters[f"b{i}"]
            )
            if i == last:
                self.CACHE[f"a{i}"] = self.CACHE[f"z{i}"]  # linear output
            else:
                self.CACHE[f"a{i}"] = self._relu(self.CACHE[f"z{i}"])
        return self.CACHE[f"a{last}"]

    def _loss_function(self, y_true, y_pred, derivative=False):
        """
        MSE loss
        """
        if not derivative:
            return np.mean((y_pred - y_true) ** 2)
        else:
            return 2.0 * (y_pred - y_true) / y_true.shape[0]

    def _relu(self, z, derivative=False):
        """
        ReLU activation
        """
        if not derivative:
            return np.where(z > 0, z, 0)
        else:
            return np.where(z > 0, 1, 0)

    def _back_prop(self, y_true, y_pred):
        """
        Backpropagation algorithm
        """
        last = len(self.layers) - 1
        for i in reversed(range(1, len(self.layers))):
            if i == last:
                self.CACHE[f"dz{i}"] = self._loss_function(
                    y_true, y_pred, derivative=True
                )
            else:
                self.CACHE[f"da{i}"] = (
                    self.CACHE[f"dz{i+1}"] @ self.parameters[f"w{i+1}"].T
                )
                self.CACHE[f"dz{i}"] = (
                    self._relu(self.CACHE[f"z{i}"], derivative=True)
                    * self.CACHE[f"da{i}"]
                )
            self.CACHE[f"dw{i}"] = self.CACHE[f"a{i-1}"].T @ self.CACHE[f"dz{i}"]
            self.CACHE[f"db{i}"] = np.sum(self.CACHE[f"dz{i}"], axis=0, keepdims=True)
        return

    def _update_params(self):
        """
        Gradient descent
        """
        for i in range(1, len(self.layers)):
            self.parameters[f"w{i}"] -= self.learning_rate * self.CACHE[f"dw{i}"]
            self.parameters[f"b{i}"] -= self.learning_rate * self.CACHE[f"db{i}"]
        return

    def train(self, X, Y, epochs=100, batch_size=32):
        """
        Train the model
        """
        assert X.shape[0] == Y.shape[0], "X and Y have different num of observations"
        assert Y.shape[1] == 1, "Y has more than 1 column"

        n_samples = X.shape[0]
        for e in range(epochs):
            indices = self.rng.permutation(n_samples)
            X_shuffled = X[indices]
            Y_shuffled = Y[indices]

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

    def predict(self, X):
        return self._forward_pass(X)
