import numpy as np

class ReLU():
    def _forward(self,input):
        return np.where(input > 0,input,0)

    def _backward(self,input):
        return np.where(input > 0,1,0)

class Tanh():
    def _forward(self,input):
        return np.sinh(input) / np.cosh(input)

    def _backward(self,input):
        return 1-  np.power(self._forward(input),2)

class Sigmoid():
    def _forward(self,input):
        return 1 / (1+np.exp(-input))

    def _backward(self,input):
        return input * (1-input)
    
