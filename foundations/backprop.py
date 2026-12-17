import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        z = np.matmul(x,w) + b
        y_hat = 1/(1+np.exp(-z))


        # Backward (chain rule)
        dL_dyhat = y_hat - y_true              # from L = 0.5 * (y_hat - y_true)^2
        dyhat_dz = y_hat * (1 - y_hat)         # sigmoid derivative
        delta = dL_dyhat * dyhat_dz            # dL/dz

        dL_dw = delta * x                      # dz/dw = x
        dL_db = delta                          # dz/db = 1

        return np.round(dL_dw, 5), round(float(dL_db), 5)        
