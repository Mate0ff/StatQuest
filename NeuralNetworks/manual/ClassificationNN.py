import numpy as np

# TODO Sprawdzicz y wysypuje sie dla probki 1
# TODO more activation functions


class ClassificationNN:
    def __init__(
        self,
        input_size: int,
        hidden_layers: list,
        output_size: int,
        learning_rate: float = 0.01,
        hidden_activation: str = "relu",
        seed=42,
    ):
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.layers = [input_size, *hidden_layers, output_size]
        self.hidden_activation = hidden_activation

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
        Forward pass algorithm
        """
        self.CACHE[f"a0"] = X
        for i in range(1, len(self.layers)):
            self.CACHE[f"z{i}"] = (
                self.CACHE[f"a{i-1}"] @ self.parameters[f"w{i}"]
                + self.parameters[f"b{i}"]
            )
            if i == len(self.layers) - 1:
                self.CACHE[f"a{i}"] = self._softmax(self.CACHE[f"z{i}"])
            else:
                self.CACHE[f"a{i}"] = self._relu(self.CACHE[f"z{i}"])
        return self.CACHE[f"a{len(self.layers)-1}"]

    def _softmax(self, y_raw):
        """
        Softmax
        """
        y_raw = y_raw - np.max(y_raw, axis=1, keepdims=True)
        exp = np.exp(y_raw)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def _relu(self, z, derivative=False):
        """
        ReLU activation
        """
        if not derivative:
            return np.where(z > 0, z, 0)
        else:
            return np.where(z > 0, 1, 0)

    def _loss_function(self, y_true, y_pred):
        """
        Cross entropy loss with clip
        """
        y_pred = np.clip(y_pred, 1e-12, 1)
        loss = np.sum(-y_true * np.log(y_pred)) / y_true.shape[0]
        return loss

    def _softmax_cross_entropy_derivative(self, y_true, y_pred):
        """
        Simplified softmax + cross_entropy derivative
        """
        return (y_pred - y_true) / y_true.shape[0]

    def _back_prop(self, y_true, y_pred):
        """
        Backpropagation algorithm
        """
        for i in reversed(range(1, len(self.layers))):
            if i == (len(self.layers) - 1):
                self.CACHE[f"dz{i}"] = self._softmax_cross_entropy_derivative(
                    y_true, y_pred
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
        assert (
            Y.shape[1] == self.output_size
        ), f"Y have different size than {self.output_size}"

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

    def predict(self, X, probs=False):
        y_raw = self._forward_pass(X)
        if probs:
            return y_raw
        return np.argmax(y_raw, axis=1)
