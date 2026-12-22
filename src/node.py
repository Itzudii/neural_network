
import random 

class Node:   
    counter = 1
    def __init__(self):
        self.id = Node.counter
        Node.counter +=1

        self.inputs = []
        self.z =  None
        self.b = random.random()
        self.w = []
        self.dz = 0

        self.dws = []
        self.dbs = []

    def calculate_z(self,inpt):
        if not self.w:
            self.w = [random.random() for _ in range(len(inpt))]
            self.dws = [[] for _ in range(len(inpt))]
        z = 0
        for i in range(len(inpt)):
            z+= inpt[i]*self.w[i]
        z+=self.b
        self.z=z
        self.inputs = inpt

        return z

    
    def calculate_z_derviative(self,dz,da,func):
            self.dz += dz * func(self.z) * da
            return 

    def calculate_weight_and_bias(self):
        for i in range(len(self.w)):
            self.dws[i].append(self.dz* self.inputs[i])

        self.dbs.append(self.dz)

    def update_weight_and_bias(self,learning_rate):
        for i in range(len(self.w)):
            dw = sum(self.dws[i])/len(self.dws[i])
            self.w[i] -= learning_rate*dw

        db = sum(self.dbs)/len(self.dbs)
        self.b -= learning_rate*db

        self.dws = [[] for _ in range(len(self.w))]
        self.dbs.clear()
         