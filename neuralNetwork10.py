import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
from utilities import *
from tqdm import tqdm
from termcolor import colored

# X,y = make_blobs(n_samples=100, n_features=2, centers=2, random_state=0)
# y = y.reshape((y.shape[0],1))

def init(dimensions):

    C = len(dimensions)
    parameters = {}

    for c in range (1, C):
        # Initialisation He pour ReLU, Xavier pour sigmoid
        if c < C - 1:  # Couches cachées (ReLU)
            parameters['W' + str(c)] = np.random.randn(dimensions[c], dimensions[c-1]) * np.sqrt(2 / dimensions[c-1])
        else:  # Dernière couche (sigmoid)
            parameters['W' + str(c)] = np.random.randn(dimensions[c], dimensions[c-1]) * np.sqrt(1 / dimensions[c-1])
        parameters['b' + str(c)] = np.zeros((dimensions[c], 1))

    return parameters

def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    expZ = np.exp(Z)
    return expZ / (np.sum(expZ, axis=0, keepdims=True) + 1e-15)


def forward_propagation_old(X, parameters):
    
    activations = {'A0': X}
    C = len(parameters) // 2 # Entire division to have a natural number

    for c in range(1, C+1):
        Z = parameters['W' + str(c)].dot(activations['A' + str(c-1)]) + parameters['b' + str(c)]
        activations['A' + str(c)] = 1 / (1 + np.exp(-Z))


    return activations

def forward_propagation(X, parameters):
    activations = {'A0': X}
    C = len(parameters)//2
    for c in range(1, C):
        Z = parameters['W'+str(c)] @ activations['A'+str(c-1)] + parameters['b'+str(c)]
        activations['Z'+str(c)] = Z
        activations['A'+str(c)] = relu(Z)

    # dernière couche (sigmoid)
    Z = parameters['W'+str(C)] @ activations['A'+str(C-1)] + parameters['b'+str(C)]
    activations['Z'+str(C)] = Z
    activations['A'+str(C)] = softmax(Z)
    return activations


def log_loss(A, y):
    epsilon = 1e-15
    m = y.shape[1]
    return 1/m * np.sum(-y * np.log(A + epsilon) - (1 - y) * np.log(1 - A + epsilon))

def log_loss_10(A, Y):
    m = Y.shape[1]
    return -np.sum(Y * np.log(A + 1e-15)) / m

def relu(Z): 
    return np.maximum(0, Z)




def back_propagation_old(y, activations, parameters):

    m = y.shape[1]
    C = len(parameters) // 2

    dZ = activations['A' + str(C)] - y

    gradients = {}

    for c in reversed(range(1, C + 1)):
        gradients['dW' + str(c)] = 1 / m * np.dot(dZ, activations['A' + str(c -1)].T)
        gradients['db' + str(c)] = 1 / m * np.sum(dZ, axis=1, keepdims=True)
        if c>1:
            dZ = np.dot(parameters['W' + str(c)].T, dZ) * activations['A' + str(c - 1)] * (1 - activations['A' + str(c - 1)])

    return gradients


def back_propagation(y, activations, parameters, lambda_=0.01):
    m = y.shape[1]
    C = len(parameters)//2
    gradients = {}
    dZ = activations['A'+str(C)] - y

    for c in reversed(range(1, C+1)):
        A_prev = activations['A'+str(c-1)]
        W = parameters['W'+str(c)]
        gradients['dW'+str(c)] = (dZ @ A_prev.T)/m + (lambda_/m)*W
        gradients['db'+str(c)] = np.sum(dZ, axis=1, keepdims=True)/m

        if c > 1:
            dA_prev = W.T @ dZ
            dZ = dA_prev * (activations['Z'+str(c-1)] > 0)
    return gradients



def update(gradients, parameters, learning_rate):

    C = len(parameters) // 2
    for c in range(1, C + 1):
        parameters['W' + str(c)] = parameters['W' + str(c)] - learning_rate * gradients['dW' + str(c)]
        parameters['b' + str(c)] = parameters['b' + str(c)] - learning_rate * gradients['db' + str(c)]
    
    return parameters


def predict(X, parameters):
    activations = forward_propagation(X, parameters)
    C = len(parameters) // 2
    A_last = activations['A' + str(C)]
    return A_last >= 0.5

def predict_10(X, parameters):
    activations = forward_propagation(X, parameters)
    C = len(parameters)//2
    A = activations['A'+str(C)]      # (10, m)
    return np.argmax(A, axis=0)      # (m,)



def visualisation(X, y, parameters, ax):
    x_min, x_max = X[0, :].min() - 0.5, X[0, :].max() + 0.5
    y_min, y_max = X[1, :].min() - 0.5, X[1, :].max() + 0.5
    h = 0.01  
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    grid_points = np.c_[xx.ravel(), yy.ravel()].T
    Z = predict(grid_points, parameters)
    Z = Z.reshape(xx.shape)
    
    ax[2].contourf(xx, yy, Z, alpha=0.3, cmap='summer')
    ax[2].contour(xx, yy, Z, colors='black', linewidths=1)
    
    ax[2].scatter(X[0, :], X[1, :], c=y.flatten(), cmap='summer', 
                  edgecolors='black', s=100, linewidths=1.5)
    
    ax[2].set_xlabel('Feature 1')
    ax[2].set_ylabel('Feature 2')
    ax[2].set_title('Frontière de décision')


def visualisation_haute_dimension(X, y, parameters, ax, n_components=2):
    """
    Visualise la frontière de décision pour des données haute dimension.
    Utilise PCA pour réduire à 2D ou 3D.
    
    Args:
        X: Données d'entrée haute dimension (n_features, m)
        y: Labels (1, m)
        parameters: Paramètres du réseau de neurones
        ax: Liste d'axes matplotlib (utilise ax[2] pour 2D ou ax[2] pour 3D)
        n_components: Nombre de composantes PCA (2 ou 3)
    """
    # Réduction de dimensionnalité avec PCA
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X.T).T  # (n_components, m)
    
    print(f'\nRéduction PCA: {X.shape[0]} dimensions → {n_components} dimensions')
    print(f'Variance expliquée: {pca.explained_variance_ratio_.sum()*100:.2f}%')
    
    if n_components == 2:
        # Visualisation 2D
        x_min, x_max = X_reduced[0, :].min() - 0.5, X_reduced[0, :].max() + 0.5
        y_min, y_max = X_reduced[1, :].min() - 0.5, X_reduced[1, :].max() + 0.5
        h = (x_max - x_min) / 100
        
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        # Reconstruire les points de la grille dans l'espace original
        grid_2d = np.c_[xx.ravel(), yy.ravel()]
        grid_original = pca.inverse_transform(grid_2d).T
        
        # Prédire sur la grille
        Z = predict(grid_original, parameters)
        Z = Z.reshape(xx.shape)
        
        ax[2].contourf(xx, yy, Z, alpha=0.3, cmap='summer')
        ax[2].contour(xx, yy, Z, colors='black', linewidths=1)
        
        ax[2].scatter(X_reduced[0, :], X_reduced[1, :], c=y.flatten(), cmap='summer', 
                      edgecolors='black', s=100, linewidths=1.5)
        
        ax[2].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax[2].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax[2].set_title('Frontière de décision (PCA 2D)')
        
    elif n_components == 3:
        # Visualisation 3D
        from mpl_toolkits.mplot3d import Axes3D
        
        # Créer une grille 3D (simplifié pour la performance)
        x_min, x_max = X_reduced[0, :].min() - 0.5, X_reduced[0, :].max() + 0.5
        y_min, y_max = X_reduced[1, :].min() - 0.5, X_reduced[1, :].max() + 0.5
        z_min, z_max = X_reduced[2, :].min() - 0.5, X_reduced[2, :].max() + 0.5
        
        # Scatter plot 3D des points
        ax_3d = plt.figure(figsize=(10, 8)).add_subplot(111, projection='3d')
        scatter = ax_3d.scatter(X_reduced[0, :], X_reduced[1, :], X_reduced[2, :], 
                               c=y.flatten(), cmap='summer', 
                               edgecolors='black', s=100, linewidths=1.5)
        
        ax_3d.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
        ax_3d.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
        ax_3d.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)')
        ax_3d.set_title('Visualisation 3D (PCA)')
        plt.colorbar(scatter, label='Classe')
        plt.savefig('visualization_3d.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('Graphique 3D sauvegardé dans visualization_3d.png')


def neural_netwrok(X_train, y_train, n1, learning_rate=0.001, n_iter=100):

    n0 = X_train.shape[0]
    n2 = y_train.shape[0]
    parameters = init(n0, n1, n2)
    parameters_test  =init(n0, n1, n2)

    train_loss = []
    train_acc = []

    for i in tqdm(range(n_iter)):
        # activation
        activations = forward_propagation(X_train, parameters)
        gradients = back_propagation(X_train, y_train, activations, parameters)
        parameters = update(gradients, parameters, learning_rate)

        if i%10 == 0: 
            # Train 
            train_loss.append(log_loss(activations['A2'], y_train))
            y_pred = predict(X_train, parameters)
            train_acc.append(accuracy_score(y_train.flatten(), y_pred.flatten())) # Applatir car plusieurs dim et skleanr n'aime pas

    plt.figure(figsize=(14,4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss, label="Train loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, label="Train acc")
    plt.legend()
    plt.savefig('new-loss.png')

    return parameters


def neural_netwrok_v2(X_train, y_train, X_test, y_test, n1, learning_rate=0.001, n_iter=100):

    n0 = X_train.shape[0]
    n2 = y_train.shape[0]
    parameters = init(n0, n1, n2)
    parameters_test = init(n0, n1, n2)

    train_loss = []
    train_acc = []

    test_loss = []
    test_acc = []

    for i in tqdm(range(n_iter)):
        # train activation
        activations = forward_propagation(X_train, parameters)
        gradients = back_propagation(X_train, y_train, activations, parameters)
        parameters = update(gradients, parameters, learning_rate)

        # test activation
        activations_test = forward_propagation(X_test, parameters_test)
        gradients_test = back_propagation(X_test, y_test, activations_test, parameters_test)
        parameters_test = update(gradients_test, parameters_test, learning_rate)

        if i%10 == 0: 
            # Train 
            train_loss.append(log_loss(activations['A2'], y_train))
            y_pred = predict(X_train, parameters)
            train_acc.append(accuracy_score(y_train.flatten(), y_pred.flatten())) # Applatir car plusieurs dim et skleanr n'aime pas

            test_loss.append(log_loss(activations_test['A2'], y_test))
            y_pred_test = predict(X_test, parameters_test)
            test_acc.append(accuracy_score(y_test.flatten(), y_pred_test.flatten()))

    plt.figure(figsize=(14,4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss, label="Train loss")
    plt.plot(test_loss, label="Test loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, label="Train acc")
    plt.plot(test_acc, label="Test acc")
    plt.legend()
    plt.savefig('global-loss.png')

    return parameters

def neural_network_vf(X, y, hidden_layers = (32, 32, 32), learning_rate = 0.1, n_iter = 1000):
    np.random.seed(42)
    # initialisation W, b
    dimensions = list(hidden_layers)
    dimensions.insert(0, X.shape[0])
    dimensions.append(y.shape[0])
    parameters = init(dimensions)

    train_loss = []
    train_acc = []
    initial_lr = learning_rate

    for i in tqdm(range(n_iter)):
        # Learning rate decay
        current_lr = initial_lr / (1 + 0.0001 * i)
        
        activations = forward_propagation(X, parameters)
        gradients = back_propagation(y, activations, parameters)
        parameters = update(gradients, parameters, current_lr)

        if i%10 == 0:
            C = len(parameters) // 2
            train_loss.append(log_loss(activations['A' + str(C)], y))
            y_pred = predict(X, parameters)
            current_accuracy = accuracy_score(y.flatten(), y_pred.flatten())
            train_acc.append(current_accuracy)
            
            # Affichage toutes les 1000 itérations
            if i % 1000 == 0:
                print(f"\nIter {i}/{n_iter} - Loss: {train_loss[-1]:.4f} - Acc: {current_accuracy*100:.2f}% - LR: {current_lr:.6f}")
        
    # Visualisation des résultats
    if X.shape[0] == 2:
        fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
        ax[0].plot(train_loss, label='train loss')
        ax[0].legend()

        ax[1].plot(train_acc, label='train acc')
        ax[1].legend()
        visualisation(X, y, parameters, ax)
        plt.savefig("final-plot.png")
    else:
        fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
        ax[0].plot(train_loss, label='train loss')
        ax[0].legend()

        ax[1].plot(train_acc, label='train acc')
        ax[1].legend()
        
        visualisation_haute_dimension(X, y, parameters, ax, n_components=2)
        plt.savefig("final-plot.png")
        
    
    return parameters


def accuracy_10(Y, preds):
    y_true = np.argmax(Y, axis=0)
    return np.mean(y_true == preds)

def neural_network_vf_10(X, Y, hidden_layers=(256,128,64,32), learning_rate=0.05, n_iter=20000):
    np.random.seed(42)

    dimensions = [X.shape[0], *hidden_layers, Y.shape[0]]  # Y.shape[0]=10
    parameters = init(dimensions)

    train_loss, train_acc = [], []
    initial_lr = learning_rate

    for i in tqdm(range(n_iter)):
        lr = initial_lr / (1 + 0.0001 * i)

        activations = forward_propagation(X, parameters)
        gradients = back_propagation(Y, activations, parameters)
        parameters = update(gradients, parameters, lr)

        if i % 100 == 0:
            C = len(parameters)//2
            loss = log_loss_10(activations['A'+str(C)], Y)
            preds = predict_10(X, parameters)
            acc = accuracy_10(Y, preds)
            train_loss.append(loss)
            train_acc.append(acc)

    return parameters, train_loss, train_acc



## Cats and Dogs
def dataset_random():
    X, y = make_circles(n_samples=100, noise=0.1, factor=0.3, random_state=0)
    X = X.T
    y = y.reshape((1, y.shape[0]))

    plt.scatter(X[0, :], X[1, :], c=y, cmap='summer')
    plt.savefig('datas.png')

    data = {
        'X': X,
        'y': y
    }

    return data


def dataset():
    X_train, y_train, X_test, y_test = load_mnist()

    X_train = X_train.T
    # X_train_reshape = X_train.reshape(-1, X_train.shape[-1]) / X_train.max()
    X_test = X_test.T
    # X_test_reshape = X_test.reshape(-1, X_test.shape[-1]) / X_train.max()

    X_train_reshape = X_train.reshape(-1, X_train.shape[-1]) / 255.0
    X_test_reshape  = X_test.reshape(-1, X_test.shape[-1]) / 255.0

    mean = X_train_reshape.mean(axis=1, keepdims=True)
    X_train_reshape -= mean
    X_test_reshape  -= mean

    m_train = X_train_reshape.shape[1]
    m_test = X_test_reshape.shape[1]
    X_test_reshape = X_test_reshape[:, :m_test]
    X_train_reshape = X_train_reshape[:, :m_train]
    y_test = y_test[:, :m_test]
    y_train = y_train[:, :m_train]

    print(X_train_reshape.shape)
    print(y_train.shape)
    print(X_test_reshape.shape)
    print(y_test.shape)

    data = {
        'X': X_train_reshape,
        'y': y_train,
        'X_test': X_test_reshape,
        'y_test': y_test,
    }
    return data

def dataset_mnist_10():
    X_train, y_train, X_test, y_test = load_mnist_10()

    # X: (m,28,28) -> (784,m)
    X_train = X_train.transpose(1, 2, 0).reshape(-1, X_train.shape[0]) / 255.0
    X_test  = X_test.transpose(1, 2, 0).reshape(-1, X_test.shape[0]) / 255.0

    mean = X_train.mean(axis=1, keepdims=True)
    X_train -= mean
    X_test  -= mean

    return {"X": X_train, "y": y_train, "X_test": X_test, "y_test": y_test}


def save_parameters(parameters):
    parameters_serializer = {}
    for key in parameters:
        parameters_serializer[key] = parameters[key].tolist()
    
    with open('weight-backup.json', 'w') as fichier:
        json.dump(parameters_serializer, fichier, indent=4)


def load_parameters(filename = "weight-backup.json"):
    with open(filename, 'r') as fichier:
        parameters_serialier = json.load(fichier)
    
    parameters = {}

    for key in parameters_serialier:
        parameters[key] = np.array(parameters_serialier[key])
    
    return parameters
        


def main_test():
    data = dataset()
    parameters = load_parameters()
    y_pred = predict(data['X_test'], parameters)

    # Comparaison avec la vérité
    acc = (accuracy_score(data['y_test'].flatten(), y_pred.flatten()) * 100)
    print("===   TRUE RESULT   -   MY RESULT ===\n")
    for i in range(0, len(y_pred[0])):
        if(data['y_test'][0][i] == y_pred[0][i]):
            print(colored(f"          {data['y_test'][0][i]}      -      {y_pred[0][i]}", "green"))
        else:
            print(colored(f"          {data['y_test'][0][i]}      -      {y_pred[0][i]}", "red"))    
        
    
    print(f"\n\n==== PERCENTAGE: {acc} ====")


def main_learn():
    data = dataset()
    parameters = neural_network_vf(data['X'], data['y'], 
                                   hidden_layers = (256, 128, 64, 32), 
                                   learning_rate = 0.05, 
                                   n_iter = 25000
                                   )
    save_parameters(parameters)
    
    # Test immédiat sur les données d'entraînement
    y_pred_train = predict(data['X'], parameters)
    train_acc = accuracy_score(data['y'].flatten(), y_pred_train.flatten())
    print(f"\n{'='*50}")
    print(f"ACCURACY SUR TRAIN: {train_acc*100:.2f}%")
    print(f"{'='*50}")


main_learn()
main_test()  
