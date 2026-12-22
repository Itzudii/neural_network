
from node import Node
from utils import get_activation_func


class Layer():
    def __init__(self,value,activation='sigmoid'):
        self.nodes = [Node() for _ in range(value)]
        self.activation = activation
        self.act_func, self.act_func_dev = get_activation_func(activation)
        self._as = [0 for _ in range(value)]

      
    def process(self,data): 
        for i,node in enumerate(self.nodes):
            z =node.calculate_z(data)
            self._as[i] = self.act_func(z)


    def get_output(self):
        return self._as.copy()

