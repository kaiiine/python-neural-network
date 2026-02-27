import h5py
import numpy as np
from tensorflow.keras.datasets import mnist

def load_data():
    train_dataset = h5py.File('datasets/trainset.hdf5', "r")
    X_train = np.array(train_dataset["X_train"][:]) # your train set features
    y_train = np.array(train_dataset["Y_train"][:]) # your train set labels

    test_dataset = h5py.File('datasets/testset.hdf5', "r")
    X_test = np.array(test_dataset["X_test"][:]) # your train set features
    y_test = np.array(test_dataset["Y_test"][:]) # your train set labels
    
    return X_train, y_train, X_test, y_test

def load_mnist(digit = 0):
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    print(y_train)
    y_train = (y_train == digit).astype(np.uint8).reshape(-1, 1)
    y_test = (y_test == digit).astype(np.uint8).reshape(-1, 1)
    print("--------------------")
    print(y_train)
    return X_train, y_train, X_test, y_test



def one_hot(y, num_classes=10):
    m = y.shape[0]
    Y = np.zeros((num_classes, m), dtype=np.float32)
    Y[y, np.arange(m)] = 1.0
    return Y

def load_mnist_10():
    (X_train, y_train_raw), (X_test, y_test_raw) = mnist.load_data()
    y_train = one_hot(y_train_raw, 10)  # (10, m_train)
    y_test  = one_hot(y_test_raw, 10)   # (10, m_test)
    return X_train, y_train, X_test, y_test
