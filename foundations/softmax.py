import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        
        exponent_X = np.exp(z - np.max(z, axis=-1, keepdims=True))
        sum_of_exponents = np.sum(exponent_X, axis=-1, keepdims=True)
        softmax = exponent_X / sum_of_exponents
        return np.round(softmax,4)
