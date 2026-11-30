import time

import numpy as np

from si.data.dataset import Dataset
from si.neural_networks.activation import ReLUActivation, SoftmaxActivation
from si.neural_networks.convolutional import Conv2D, MaxPooling2D, Flatten
from si.neural_networks.layers import DenseLayer
from si.neural_networks.losses import CategoricalCrossEntropy
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.optimizers import SGD


def load_mnist():
    """MNIST via torchvision (como no notebook), mas usando só .data e .targets como numpy."""
    import torchvision
    train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
    test = torchvision.datasets.MNIST(root='./data', train=False, download=True)

    def prepare(images, targets):
        X = images.numpy().astype(np.float64) / 255.0          # [0, 1]
        X = X.reshape(-1, 28, 28, 1)                           # channels last
        y = np.eye(10)[targets.numpy()]                        # one-hot
        return X, y

    return prepare(train.data, train.targets), prepare(test.data, test.targets)


# métrica: a classe prevista é a de maior probabilidade
accuracy_onehot = lambda y_true, y_pred: float(np.mean(np.argmax(y_true, axis=1) == np.argmax(y_pred, axis=1)))


def scale_dense_weights(net):
    """
    A DenseLayer inicializa os pesos em [-0.5, 0.5], o que é demasiado para camadas com muitas entradas
    (a Dense depois do Flatten da CNN tem 1352): os logits iniciais ficam enormes, o softmax satura e o
    treino fica instável. Aqui reescalamos os pesos para um desvio padrão de 1 / sqrt(n_entradas).
    """
    for layer in net.layers:
        if isinstance(layer, DenseLayer):
            fan_in = layer.weights.shape[0]
            layer.weights = np.random.randn(*layer.weights.shape) / np.sqrt(fan_in)
    return net


def build_cnn():
    net = NeuralNetwork(epochs=5, batch_size=32, optimizer=SGD, learning_rate=0.003, momentum=0.9,
                        loss=CategoricalCrossEntropy, metric=accuracy_onehot, verbose=True)
    net.add(Conv2D(8, 3, input_shape=(28, 28, 1)))   # (26, 26, 8)
    net.add(ReLUActivation())
    net.add(MaxPooling2D(2))                         # (13, 13, 8)
    net.add(Flatten())                               # (1352,)
    net.add(DenseLayer(10))
    net.add(SoftmaxActivation())
    return scale_dense_weights(net)


def build_dense():
    net = NeuralNetwork(epochs=5, batch_size=32, optimizer=SGD, learning_rate=0.003, momentum=0.9,
                        loss=CategoricalCrossEntropy, metric=accuracy_onehot, verbose=True)
    net.add(Flatten(input_shape=(28, 28, 1)))        # (784,)
    net.add(DenseLayer(17))
    net.add(ReLUActivation())
    net.add(DenseLayer(10))
    net.add(SoftmaxActivation())
    return scale_dense_weights(net)


def test_accuracy(net, X, y, chunk=1000):
    """Previsões por blocos (a convolução em numpy gasta muita memória com tudo de uma vez)."""
    preds = np.concatenate([net.predict(Dataset(X[i:i + chunk], y[i:i + chunk]))
                            for i in range(0, len(X), chunk)])
    return accuracy_onehot(y, preds)


def run(name, net, train, X_test, y_test):
    print(f"\n=== {name} | parâmetros: {sum(l.parameters() for l in net.layers):,} ===")
    t0 = time.time()
    net.fit(train)
    elapsed = time.time() - t0
    acc = test_accuracy(net, X_test, y_test)
    print(f"{name}: accuracy no teste = {acc:.4f} | tempo de treino = {elapsed:.0f} s")
    return acc, elapsed


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_mnist()
    train = Dataset(X_train, y_train)

    np.random.seed(0)
    run("CNN (Conv2D 8x3x3)", build_cnn(), train, X_test, y_test)
    np.random.seed(0)
    run("Densa (17 neurónios)", build_dense(), train, X_test, y_test)
