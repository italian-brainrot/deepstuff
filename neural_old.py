import numpy as np, random

class nn1:
    def __init__(self, shape, layers=[10,2]):
        self.shape=shape
        self.length=np.prod(shape)
        layers.insert(0,self.length)
        self.network=list(list(0 for _ in range(layer)) for layer in layers)
        self.weights=list(list([] for _ in range(layer)) for layer in layers[:-1])
        self.biases=list(list(0 for _ in range(layer)) for layer in layers)
        for layer in range(len(layers)-1):
            for node in range(layers[layer]):
                self.weights[layer][node]=list(random.uniform(-1,1) for _ in range(layers[layer+1]))
        self.layers=layers

    def __str__(self):
        return f"{self.layers}"

    # [layer1]              [layer2]
    # [n1]      [n2]        [n1]        [n2]
    # [c1][c2]  [c1][c2]    [c1][c2]    [c1][c2]
    def predict(self, data):
        self.network=list(list(0 for _ in range(layer)) for layer in self.layers)
        if not isinstance(data, np.ndarray): data=np.asarray(data)
        if data.shape != self.shape: print(f'It is recommended to keep all data the same shape - {self.shape}, but it is {data.shape}')
        data=data.flatten()
        assert np.max(data)<=1, f"data should be in 0-1 float format, but it is in {np.min(data)} - {np.max(data)}. Consider doing data = (data - {np.min(data)}) / {np.max(data)-np.min(data)}"
        assert len(data)==self.length, f"Data should be {self.length} values, but it is {len(data)}"
        self.network[0]=data
        for layer in range(len(self.layers)-1):
            for node in range(self.layers[layer]):
                for weight in range(self.layers[layer+1]):
                    print(f'network[{layer+1}][{weight}] += (network[{layer}][{node}] * weight [{layer}][{node}][{weight}]) = {self.network[layer+1][weight]} + ({self.network[layer][node]} * {self.weights[layer][node][weight]}) = ', end='')
                    self.network[layer+1][weight] += ( self.network[layer][node] * self.weights[layer][node][weight] )
                    print(f'{self.network[layer+1][weight]}')
            print(f'normalized: {self.network[layer+1]} = ', end='')
            self.network[layer+1] = list(1 / (1 + (math.e**(-(self.network[layer+1][i]+self.biases[layer+1][i]))) ) for i in range(self.layers[layer+1]))
            print(f'{self.network[layer+1]}')
        cum=np.sum(self.network[-1])
        if cum!=0: self.network[-1]=(np.asarray(self.network[-1]))/cum
        return self.network[-1]

    def train_simple(self, data, desired, rate=0.01):
        nn1.predict(self, data=data)
        cost=list((self.network[-1][i] - desired[i])**2 for i in range(self.layers[-1]))
        cost=np.sum(cost)
        rate*=cost
        print(f'success: {cost}')
        for layer in range(len(self.layers)-1):
            for node in range(self.layers[layer]):
                for weight in range(len(self.weights[layer][node])):
                    print(f'self.weights[{layer}][{node}][{weight}] += (self.network[{layer}][{node}] * rate) = {self.weights[layer][node][weight]} + {(self.network[layer][node] * rate)} = {self.weights[layer][node][weight] + (self.network[layer][node] * rate)}')
                    self.weights[layer][node][weight] = max(min(self.weights[layer][node][weight] + (self.network[layer][node] * rate), 1),-1)

    def node_average(self, layer, node):
        weights=list(self.weights[layer-1][i][node] for i in range(self.layers[layer-1]))
        if layer==1: return np.asarray(weights).reshape(self.shape)
        else:
            image=np.zeros(shape=self.shape)
            data=list(nn1.node_average(self, layer=layer-1, node=n) for n in range(self.layers[layer-1]))
            for i in range(self.layers[layer-1]):
                #print(data[i][1]*weights[i],weights[i])
                image+=data[i]*weights[i]
                #print('max:',np.max(image))
            return image

        # for layer in range(1, layer):
        #     for node in range(self.layers[layer]):
        #         for weight in range(len(self.weights[layer][node])):

class nn2():
    def _forward_propagation(self, shape, layers=2, layer_size=6):
        self.shape=shape
        self.length=np.prod(shape)
        layers.insert(0,self.length)
        
        np.random.seed(1)
        self.l_hidden = np.random.randn(layers, layer_size) # layers * layer_size random matrix
        self.network=list(list(0 for _ in range(layer)) for layer in layers)
        self.weights=list(list([] for _ in range(layer)) for layer in layers[:-1])
        self.biases=list(list(0 for _ in range(layer)) for layer in layers)
        for layer in range(len(layers)-1):
            for node in range(layers[layer]):
                self.weights[layer][node]=list(random.uniform(-1,1) for _ in range(layers[layer+1]))
        self.layers=layers

    def _sigmoid(self, z):
        return 1/(1+np.exp(-z))
    