import numpy as np, math, random,cv2

def _sigmoid(weighted_sum):
    """normalizes the weighted sum - 1 / (1 + e^(-x)), squshes it into (-1 : 1)"""
    return 1 / (1 + np.exp(-weighted_sum))

def _ReLU(data):
        return np.maximum(0, data)
    
def _softmax(data):
        data_exponentiated=np.exp(data)
        return data_exponentiated / np.sum(data_exponentiated)

def _neuron(inputs, weights, bias):
    """inputs - all values of neurons in previous layer;
    weights - strengths of connections to that neuron from all neurons in previous layer;
    bias - a value to fine-tune sensitivity of that neuron."""
    output=bias # identical to adding bias later
    for i in range(len(inputs)):
        output += weights[i]*inputs[i] # weighted sum: each neuron from previous layer * strength of its connection
    return _sigmoid(output) # a activation function

class neural_network:
    def __init__(self, input_shape, layers) -> None:
        self.shape=input_shape
        self.input_length=np.prod(self.shape)
        self.output_length=layers[-1]
        self.layers = layers
        self.layers.insert(0, self.input_length)
        self.layer_count=len(self.layers)
        self.network=list([] for layer in range(self.layer_count))

        self.network[0] = list([0, None, None] for neuron in range(layers[-1]))
        for layer in range(1,self.layer_count):
            self.network[layer]=list([ 0, np.random.rand(self.layers[layer-1]), np.random.uniform() ] for neuron in range(self.layers[layer]))
            # layer - neuron - [value] / [weights] (random 0-1 per each neuron in next layer) / [bias] ( random 0-1)
            # so to access a value I'd do self.network[layer][neuron][0]
            # to access a weight - self.network[layer][neuron][1][next_layer_neuron]
    
    def __str__(self) -> str:
        return f'{len(self.network)} layers; layer lengths: {list(len(layer) for layer in self.network)}'

    def _get_values(self, layer):
        """Get values for all neuron values from a layer"""
        return list(self.network[layer][neuron][0] for neuron in range(self.layers[layer]))
 
    def _get_weights(self, layer, neuron):
        """Get weights for all connections from a neuron"""
        return list(self.network[layer+1][next_neuron][1][neuron] for next_neuron in range(self.layers[layer+1]))

    def _neuron(self, layer, neuron, inputs):
        """calculates neuron value - takes inputs (neuron values from previous layers) and weights, calculates weighted sum, adds bias, and applies activation function"""
        weights=self.network[layer][neuron][1]
        bias=self.network[layer][neuron][2]
        output=bias
        for i in range(self.layers[layer-1]):
            output += weights[i]*inputs[i] # weighted sum: each neuron from previous layer * strength of its connection
        return _sigmoid(output) # a activation function

    def predict(self, data):
        layer=0
        data=data.flatten()
        # I assign data to first layer in a stupid way because i am stupid and if you dont like it i didnt ask 
        self.network[0] = list([ data[neuron], np.random.rand(self.layers[layer+1]), np.random.uniform() ] for neuron in range(self.layers[layer]))
        for layer in range(1, self.layer_count):
            inputs = neural_network._get_values(self, layer-1)
            for neuron in range(self.layers[layer]):
                self.network[layer][neuron][0] = neural_network._neuron(self, layer=layer, neuron=neuron, inputs=inputs)
        return neural_network._get_values(self, layer=self.layer_count-1)

class neural_network2:
    def __init__(self, input_shape, layers) -> None:
        self.shape=input_shape
        self.input_length=np.prod(self.shape)
        self.output_length=layers[-1]
        self.layers = layers
        #self.layers.insert(0, self.input_length)
        self.layer_count=len(self.layers)
        self.network=list([] for layer in range(self.layer_count))
        for layer in range(0, self.layer_count):
            if layer == 0: size=(self.layers[layer], self.input_length)
            else: size = (self.layers[layer], self.layers[layer-1])
            self.network[layer] = [np.random.uniform(low=-0.5, high=0.5, size=size), np.random.uniform(low=-0.5, high=0.5, size=(self.layers[layer], 1))]
            # layer - weights / biases
        
    def forward_propagation(self, data, activation_functions=None):
        if activation_functions is None: activation_functions=list(_ReLU for _ in range(self.layer_count-1))+[_softmax]
        self.data=[data.flatten()]
        for layer in self.layers[:-1]:
            self.data.append(np.zeros(shape=layer))
        for layer in range(self.layer_count):
            #print(layer, activation_functions[layer].__name__)
            # we basically compute weights and biases on data and apply an activation function.
            self.data[layer] = activation_functions[layer]( self.network[layer][0] . dot(self.data[layer]) + self.network[layer][1] )
            # print('_'*20)
            # for i in self.data:
            #     print(np.round(i,2).tolist())
                
    def backwards_propagation(self, data):
        pass

np.random.seed(0)
input_values = np.around(np.random.uniform(size=10), decimals=2)
network=neural_network2(input_shape=input_values.shape, layers=[10,10,10])
# print(network)
print(network.forward_propagation(input_values))
# print(input_values)
#print(network.predict(input_values))

# input()
# image=cv2.imread('stuff.jfif')
# network=neural_network(input_shape=(image.shape), layers=[10,10])
# print(network)
# print(network.network[0][0][1])