class sequence_predictor:
    def __init__(self): assert False, 'sequence_predictor is an abstract class'
    def train(self): assert False, 'sequence_predictor is an abstract class'
    def predict(self): assert False, 'sequence_predictor is an abstract class'


import random, itertools
class Markov1(sequence_predictor):
    def __init__(self, order = 1, gen = 1):
        """`order` - how many previous elements are considered
        
        `gen` - how many elements will be generated
        
        `increment` - how many elements will be incremented at each step"""
        self.order = order
        self.gen = gen

        self.data = {}

    def train(self, data: list, loop = False, increment = 1):
        if loop: data = data + data[0]
        data = tuple(data)
        for i in range(0, len(data), increment):
            element = data[i:i+self.order]
            generated = data[i+self.order:i+self.order+self.gen]
            if element in self.data:
                if generated in self.data[element]: self.data[element][generated] += 1
                else: self.data[element][generated] = 1
            else: self.data[element] = {generated: 1}

    def predict(self, data: list, k, mode = 'max', fallback = False):
        # a: b: 4
        if k>1 or k==-1:
            predicted = data if data else [self.predict(None, 1)]
            for _ in range(k if k>1 else 999999999999): 
                prediction = self.predict(predicted, 1, mode, fallback)
                print('prediction:', prediction)
                if not prediction: break
                predicted.append(prediction)
            return predicted
        data = tuple(data[-self.order:])
        if data in self.data:
            if mode == 'max': return sorted(self.data[data].items(), key = lambda x: x[1])[-1][0][0]
            elif mode == 'min': return sorted(self.data[data].items(), key = lambda x: x[1])[0][0][0]
            elif mode == 'weighted': return random.choices(list(self.data[data].keys()), weights = list(self.data[data].values()), k=1)[0][0]
            elif mode == 'random': return random.choice(list(self.data[data].keys()))

        else:
            if fallback or not data: return random.choice(list(self.data.keys()))
            else: return fallback


q = Markov1(order = 1, gen = 1)
q.train([7, 4, 7, 7, 4,6 ,7, 8])
print(q.predict(data = [7], k = 10, mode = 'weighted'))