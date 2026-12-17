import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))

        n_samples, n_features = X.shape

        # w = np.random.randn(n_features) * np.sqrt(2/n_features)
        w = np.zeros(n_features)
        b = 0


        for _ in range(epochs):

            y_hat = X @ w + b
            
            error = y_hat - y
            

            dl_dw =  (2/n_samples) * (X.T @ error)
            dl_db =  (2/n_samples) * np.sum(error)

            w -= lr * dl_dw
            b -= lr * dl_db

        return (np.round(w,5), np.round(b,5))



               
