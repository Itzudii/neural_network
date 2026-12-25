
from utils import get_loss_func


class Sequential:
    def __init__(self,layers,learning_rate = 0.01, optimizer = 'sgd', loss= "sse"):
        if optimizer not in ("sgd", "batch"):
            raise ValueError("Unsupported optimizer")
        self.layers = layers
        self.learning_rate = learning_rate
        self.loss = loss
        self.optimizer = optimizer
        self.loss_func, self.loss_func_dev= get_loss_func(loss)

    def predic(self,inpt): 
        # inputlayer dircet pass inputto output
        out = inpt

        # hidden layer strt here
        for layer in self.layers:
            layer.process(out)
            predic = layer.get_output()
            out = predic
        return predic

    def calculation_loss(self,layer,out):
        loss = []
        no_ofnodes = len(layer.nodes)
        for i in range(no_ofnodes):
            o = out[i]
            if self.loss == 'mse':
                l = self.loss_func(layer._as[i],o)/no_ofnodes
                da = self.loss_func_dev(layer._as[i],o)/no_ofnodes
            else:
                l = self.loss_func(layer._as[i],o)
                da = self.loss_func_dev(layer._as[i],o)

            loss.append([l,da])

        return loss

    def clean_dx_before_next_iter(self):
        # clean output before next itraction to prvent mix up
        for layer in self.layers:
                for node in layer.nodes:
                    node.dz = 0

    def _back_prop(self, loss):    
                
        pre_layer = None
        for layer in self.layers[::-1]:
            if not pre_layer:
                for i in range(len(layer.nodes)):
                    node = layer.nodes[i]
                    l ,da = loss[i]
                    node.calculate_z_derviative(1,da,layer.act_func_dev)
                    node.calculate_weight_and_bias()
            else:
                for i in range(len(layer.nodes)):
                    for snode in pre_layer.nodes:
                        node = layer.nodes[i]
                        da = snode.w[i]
                        dz_ = snode.dz
                        node.calculate_z_derviative(dz_,da,layer.act_func_dev)
                    node.calculate_weight_and_bias()
                # for node in layer.nodes:
                        
            pre_layer = layer


    def _gradent_decent(self):
        lr = self.learning_rate
        for layer in self.layers:
            for node in layer.nodes:
                node.update_weight_and_bias(lr)
            

    def fit(self,trainx,trainy,epoch=100):
        for i in range(epoch):
            for inpt,out in zip(trainx,trainy):
                p = self.predic(inpt)
                self.clean_dx_before_next_iter()
                loss = self.calculation_loss(self.layers[-1],out)
                self._back_prop(loss)
                if self.optimizer == 'sgd':
                    self._gradent_decent()
                
            if self.optimizer == 'batch':
                self._gradent_decent()
            

            print(f'''
========================================================
epoch:{i:6} | prediction:{p} | LOSS: {loss[0][0]}
========================================================''')


        