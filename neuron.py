import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import accuracy_score
from utilities import *
from tqdm import tqdm

# X,y = make_blobs(n_samples=100, n_features=2, centers=2, random_state=0)
# y = y.reshape((y.shape[0],1))

def init(X):
    w = np.random.randn(X.shape[1], 1)
    b = np.random.randn(1)
    return (w, b)


def model(X, w, b):
    Z = X.dot(w) + b
    A = 1/(1 + np.exp(-Z))
    return A


def log_loss(A, y):
    epsilon = 1e-15
    return 1/len(y) * np.sum(-y * np.log(A + epsilon) - (1 - y) * np.log(1 - A + epsilon))


def gradients(A, X, y):
    dW = 1 / len(y) * np.dot(X.T, A - y)
    db = 1 / (len(y) * np.sum(A - y))
    return (dW, db)



def update(dW, db, W, b, learning_rate):
    W = W - learning_rate * dW
    b = b - learning_rate * db
    return (W, b)


def predict(X, W, b):
    A = model(X, W, b)
    return A >= 0.5


def artificial_neuron(X_train, y_train, X_test, y_test, learning_rate=0.001, n_iter=100):
    W, b = init(X_train)

    train_loss = []
    train_acc = []
    
    test_loss = []
    test_acc = []

    for i in tqdm(range(n_iter)):
        # activation
        A = model(X_train, W, b)
        A_test = model(X_test, W, b)

        if i%10 == 0: 
            # Train 
            train_loss.append(log_loss(A, y_train))
            y_pred = predict(X_train, W, b)
            train_acc.append(accuracy_score(y_train, y_pred))

            # Test
            test_loss.append(log_loss(A_test, y_test))
            y_pred = predict(X_test, W, b)
            test_acc.append(accuracy_score(y_test, y_pred))

        # upgrade
        dW, db = gradients(A, X_train, y_train)
        W, b = update(dW, db, W, b, learning_rate)

    plt.figure(figsize=(12,4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss, label="Train loss")
    plt.plot(test_loss, label="Test loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(train_acc, label="Train acc")
    plt.plot(test_acc, label="Test acc")
    plt.legend()
    plt.savefig('loss.png')

    return (W, b)


## Cats and Dogs

X_train, y_train, X_test, y_test = load_data()
X_train_reshape = X_train.reshape(X_train.shape[0], -1) / X_train.max()

X_test_reshape = X_test.reshape(X_test.shape[0], -1) / X_train.max()

W, b = artificial_neuron(X_train_reshape, y_train, X_test_reshape, y_test,  learning_rate=0.01, n_iter=10000)