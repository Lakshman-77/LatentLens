import numpy as np


def tanh(z):
    return np.tanh(z)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def one_hot(y, num_classes):
    result = np.zeros((len(y), num_classes), dtype=np.float32)
    result[np.arange(len(y)), y] = 1.0
    return result


def cross_entropy(y_true, y_prob):
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return -np.mean(np.sum(y_true * np.log(y_prob), axis=1))


class FCNN:
    def __init__(self, architecture, rng, input_dim=784, output_dim=5):
        if min(input_dim, output_dim, *architecture) < 1:
            raise ValueError("Layer widths must be positive")
        layer_sizes = [input_dim] + list(architecture) + [output_dim]

        self.weights = []
        self.biases = []

        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))

            W = rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)

            b = np.zeros(fan_out, dtype=np.float32)

            self.weights.append(W)
            self.biases.append(b)

    def copy_parameters(self):
        return {
            "weights": [w.copy() for w in self.weights],
            "biases": [b.copy() for b in self.biases],
        }

    def set_parameters(self, parameters):
        self.weights = [w.copy() for w in parameters["weights"]]
        self.biases = [b.copy() for b in parameters["biases"]]

    def forward(self, X, parameters=None):

        if parameters is None:
            weights = self.weights
            biases = self.biases
        else:
            weights = parameters["weights"]
            biases = parameters["biases"]

        activations = [X]
        pre_activations = []

        a = X

        # Hidden layers: tanh activation
        for layer in range(len(weights) - 1):
            z = a @ weights[layer] + biases[layer]

            pre_activations.append(z)

            a = tanh(z)

            activations.append(a)

        # Output layer: softmax
        z = a @ weights[-1] + biases[-1]

        pre_activations.append(z)

        probabilities = softmax(z)

        activations.append(probabilities)

        return activations, pre_activations

    def loss_and_gradients(self, X, y, parameters=None):

        y_one_hot = one_hot(y, self.biases[-1].size)

        activations, _ = self.forward(X, parameters)

        loss = cross_entropy(y_one_hot, activations[-1])

        if parameters is None:
            weights = self.weights
            biases = self.biases
        else:
            weights = parameters["weights"]
            biases = parameters["biases"]

        grad_weights = [None] * len(weights)
        grad_biases = [None] * len(biases)

        # Softmax + cross-entropy derivative
        delta = (activations[-1] - y_one_hot) / len(X)

        # Output layer gradients
        grad_weights[-1] = activations[-2].T @ delta

        grad_biases[-1] = np.sum(delta, axis=0)

        # Backpropagate through tanh hidden layers
        for layer in range(len(weights) - 2, -1, -1):

            tanh_derivative = 1.0 - activations[layer + 1] ** 2

            delta = (delta @ weights[layer + 1].T) * tanh_derivative

            grad_weights[layer] = activations[layer].T @ delta

            grad_biases[layer] = np.sum(delta, axis=0)

        return loss, {"weights": grad_weights, "biases": grad_biases}

    def predict_proba(self, X):
        return self.forward(X)[0][-1]

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
