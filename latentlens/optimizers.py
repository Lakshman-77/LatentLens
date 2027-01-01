import numpy as np

ETA = 0.001
MOMENTUM = 0.9
RMSPROP_BETA = 0.99
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
EPS = 1e-8


def zero_like_parameters(parameters):
    return {
        "weights": [np.zeros_like(w) for w in parameters["weights"]],
        "biases": [np.zeros_like(b) for b in parameters["biases"]],
    }


def subtract_scaled(parameters, gradients, scale):
    for i in range(len(parameters["weights"])):
        parameters["weights"][i] -= scale * gradients["weights"][i]
        parameters["biases"][i] -= scale * gradients["biases"][i]


class SGDOptimizer:
    def __init__(self, learning_rate=ETA):
        self.learning_rate = learning_rate

    def step(self, model, X, y):
        loss, grads = model.loss_and_gradients(X, y)
        subtract_scaled(
            {"weights": model.weights, "biases": model.biases},
            grads,
            self.learning_rate,
        )
        return loss


class MomentumOptimizer:
    def __init__(self, learning_rate=ETA, momentum=MOMENTUM):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity = None

    def initialize(self, parameters):
        self.velocity = zero_like_parameters(parameters)

    def step(self, model, X, y):
        loss, grads = model.loss_and_gradients(X, y)

        for i in range(len(model.weights)):
            self.velocity["weights"][i] = (
                self.momentum * self.velocity["weights"][i]
                - self.learning_rate * grads["weights"][i]
            )
            self.velocity["biases"][i] = (
                self.momentum * self.velocity["biases"][i]
                - self.learning_rate * grads["biases"][i]
            )

            model.weights[i] += self.velocity["weights"][i]
            model.biases[i] += self.velocity["biases"][i]

        return loss


class NAGOptimizer:
    def __init__(self, learning_rate=ETA, momentum=MOMENTUM):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity = None

    def initialize(self, parameters):
        self.velocity = zero_like_parameters(parameters)

    def step(self, model, X, y):
        # Look-ahead parameters:
        # w_lookahead = w + alpha * previous_delta_w
        lookahead = {
            "weights": [
                w + self.momentum * v
                for w, v in zip(model.weights, self.velocity["weights"])
            ],
            "biases": [
                b + self.momentum * v
                for b, v in zip(model.biases, self.velocity["biases"])
            ],
        }

        loss, grads = model.loss_and_gradients(X, y, lookahead)

        for i in range(len(model.weights)):
            self.velocity["weights"][i] = (
                self.momentum * self.velocity["weights"][i]
                - self.learning_rate * grads["weights"][i]
            )
            self.velocity["biases"][i] = (
                self.momentum * self.velocity["biases"][i]
                - self.learning_rate * grads["biases"][i]
            )

            model.weights[i] += self.velocity["weights"][i]
            model.biases[i] += self.velocity["biases"][i]

        return loss


class AdaGradOptimizer:
    def __init__(self, learning_rate=ETA, epsilon=EPS):
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.accumulator = None

    def initialize(self, parameters):
        self.accumulator = zero_like_parameters(parameters)

    def step(self, model, X, y):
        loss, grads = model.loss_and_gradients(X, y)

        for i in range(len(model.weights)):
            self.accumulator["weights"][i] += grads["weights"][i] ** 2
            self.accumulator["biases"][i] += grads["biases"][i] ** 2

            model.weights[i] -= (
                self.learning_rate
                * grads["weights"][i]
                / (np.sqrt(self.accumulator["weights"][i]) + self.epsilon)
            )
            model.biases[i] -= (
                self.learning_rate
                * grads["biases"][i]
                / (np.sqrt(self.accumulator["biases"][i]) + self.epsilon)
            )

        return loss


class RMSPropOptimizer:
    def __init__(self, learning_rate=ETA, beta=RMSPROP_BETA, epsilon=EPS):
        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon
        self.second_moment = None

    def initialize(self, parameters):
        self.second_moment = zero_like_parameters(parameters)

    def step(self, model, X, y):
        loss, grads = model.loss_and_gradients(X, y)

        for i in range(len(model.weights)):
            self.second_moment["weights"][i] = (
                self.beta * self.second_moment["weights"][i]
                + (1.0 - self.beta) * grads["weights"][i] ** 2
            )
            self.second_moment["biases"][i] = (
                self.beta * self.second_moment["biases"][i]
                + (1.0 - self.beta) * grads["biases"][i] ** 2
            )

            model.weights[i] -= (
                self.learning_rate
                * grads["weights"][i]
                / (np.sqrt(self.second_moment["weights"][i]) + self.epsilon)
            )
            model.biases[i] -= (
                self.learning_rate
                * grads["biases"][i]
                / (np.sqrt(self.second_moment["biases"][i]) + self.epsilon)
            )

        return loss


class AdamOptimizer:
    def __init__(
        self,
        learning_rate=ETA,
        beta1=ADAM_BETA1,
        beta2=ADAM_BETA2,
        epsilon=EPS,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.first_moment = None
        self.second_moment = None
        self.t = 0

    def initialize(self, parameters):
        self.first_moment = zero_like_parameters(parameters)
        self.second_moment = zero_like_parameters(parameters)
        self.t = 0

    def step(self, model, X, y):
        loss, grads = model.loss_and_gradients(X, y)

        self.t += 1

        for i in range(len(model.weights)):
            self.first_moment["weights"][i] = (
                self.beta1 * self.first_moment["weights"][i]
                + (1.0 - self.beta1) * grads["weights"][i]
            )
            self.first_moment["biases"][i] = (
                self.beta1 * self.first_moment["biases"][i]
                + (1.0 - self.beta1) * grads["biases"][i]
            )

            self.second_moment["weights"][i] = (
                self.beta2 * self.second_moment["weights"][i]
                + (1.0 - self.beta2) * grads["weights"][i] ** 2
            )
            self.second_moment["biases"][i] = (
                self.beta2 * self.second_moment["biases"][i]
                + (1.0 - self.beta2) * grads["biases"][i] ** 2
            )

            m_hat_w = self.first_moment["weights"][i] / (1.0 - self.beta1**self.t)
            m_hat_b = self.first_moment["biases"][i] / (1.0 - self.beta1**self.t)

            v_hat_w = self.second_moment["weights"][i] / (1.0 - self.beta2**self.t)
            v_hat_b = self.second_moment["biases"][i] / (1.0 - self.beta2**self.t)

            model.weights[i] -= (
                self.learning_rate * m_hat_w / (np.sqrt(v_hat_w) + self.epsilon)
            )
            model.biases[i] -= (
                self.learning_rate * m_hat_b / (np.sqrt(v_hat_b) + self.epsilon)
            )

        return loss


def initialize_optimizer_state(optimizer, parameters):
    if hasattr(optimizer, "initialize"):
        optimizer.initialize(parameters)


def batch_iterator(indices, batch_size):
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


OPTIMIZERS = {
    "sgd": SGDOptimizer,
    "batch": SGDOptimizer,
    "momentum": MomentumOptimizer,
    "nag": NAGOptimizer,
    "adagrad": AdaGradOptimizer,
    "rmsprop": RMSPropOptimizer,
    "adam": AdamOptimizer,
}
