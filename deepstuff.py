import cv2,numpy as np,random, math, matplotlib.pyplot as plt

def approximate(data, mode='brute', iterations=10000, population=100):
    if not isinstance(data, np.ndarray): data=np.array(data)
    minimum=np.min(data)
    maximum=np.max(data)
    shape=data.shape
    length=np.prod(shape)

    if mode=='brute':
        data=data.flatten()
        reconstructed=np.random.uniform(minimum, maximum, size=length)
        difference=np.average(np.abs(data - reconstructed))
        for i in range(iterations):
            generated=np.random.uniform(minimum, maximum, size=length)
            if np.average(np.abs(data - generated))<difference: 
                reconstructed=generated
                difference=np.average(np.abs(data - reconstructed))
                print(difference,i)
        reconstructed.reshape(shape)

    if mode=='brute-layer':
        data=data.flatten()
        reconstructed=np.random.uniform(minimum, maximum, size=shape)
        difference=np.average(np.abs(data - reconstructed))
        for i in range(iterations):
            generated=np.random.uniform(minimum, maximum, size=shape)
            if np.average(np.abs(data - (generated+reconstructed)/2))<difference: 
                reconstructed=(generated+reconstructed)/2
                difference=np.average(np.abs(data - reconstructed))
                print(difference,i)
        reconstructed.reshape(shape)
    
    if mode=='brute-population':
        data=data.flatten()
        reconstructed=np.random.uniform(minimum, maximum, size=shape)
        difference=np.average(np.abs(data - reconstructed))
        for i in range(iterations):
            generated=tuple(np.random.uniform(minimum, maximum, size=shape) for i in range(population))
            rand_difference = list(np.average(np.abs(data - (i+reconstructed)/2)) for i in generated)
            lowest=min(rand_difference)
            if lowest<difference:
                reconstructed=(reconstructed+generated[rand_difference.index(lowest)])/2
                difference=np.average(np.abs(data - reconstructed))
                print(difference,i)
        reconstructed.reshape(shape)

    if mode=='brute-point':
        reconstructed=np.zeros(shape=shape)
        difference=np.average(np.abs(data - reconstructed))
        point=list(shape)
        for i in range(iterations):
            for coord in range(len(shape)):
                point[coord]=random.randint(1,shape[coord])-1
            value=random.randint(minimum,maximum)
            generated=reconstructed.copy()
            generated[tuple(point)]=value
            if np.average(np.abs(data - (generated)))<difference: 
                reconstructed[tuple(point)]=value
                difference=np.average(np.abs(data - reconstructed))
                #print(difference,i)

    if mode=='brute-square':
        reconstructed=np.zeros(shape=shape)
        difference=np.average(np.abs(data - reconstructed))
        point=list([] for i in range(len(shape)))
        for i in range(iterations):
            for j in range(len(shape)):
                point[j]=[random.randint(1,shape[j])-1,random.randint(1,shape[j])-1]
            value=random.uniform(minimum,maximum)
            randomgen=reconstructed.copy()
            #print(point[0], point[1], random.shape)
            randomgen[ tuple(slice(*tup) for tup in point) ]=value
            if np.average(np.abs(data - (randomgen)))<difference: 
                reconstructed=randomgen.copy()
                difference=np.average(np.abs(data - reconstructed))
                print(difference,i)

    
    return reconstructed,difference

class learner_list:
    def __init__(self):
        self.model=[]
        self.weights=[]

    def __str__(self):
        return f'Model knows {len(self.model)} unique combinations! Most common combinations are {self.model[np.argmax(self.weights)]} - {np.max(self.weights)} occurences'

    def learn(self, data, mode='ones2', word_length=2, flatten=True):
        if isinstance(data, str): data=list(data)
        length=len(data)

        if mode=='ones1':
            for i in range(len(data)-1):
                value=data[i:i+2]
                #print(value, self.model, self.weights)
                if value not in self.model:
                    self.model.append(value)
                    self.weights.append(1)
                else: self.weights[self.model.index(value)]+=1
        
        if mode=='ones2':
            #if isinstance(data, str): data=[data[i:i + word_length] for i in range(0, len(data), word_length)]
            if isinstance(data, list): data=np.asarray(data)
            #print(data)
            shape=[int(length//word_length)*word_length, word_length]
            length=int(length//word_length) * word_length
            shape
            data=data[:length]
            datacopy=data.copy()
            data=[]
            for i in range(word_length):
                data.extend(np.insert(datacopy, 0, np.zeros(i))[:length])
            data=np.asarray(data).reshape(shape)
            #for i in data: print(i)
            data=np.unique(data, axis=0, return_counts=True)
            self.model=data[0]
            self.weights=data[1]

        print(f'learned {word_length} - length words!')

    def generate(self, length):
        #print(lengh)
        generated=random.choices(self.model, weights=self.weights)[0].tolist()
        choice=generated[1:]
        self.model=np.asarray(self.model)
        self.weights=np.asarray(self.weights)
        for i in range(length-1):
            if i%1000==0: print(i)
            #print(self.model)
            possible_mask=self.model[:,0:len(choice)]==choice
            possible_mask=possible_mask.all(axis=1)
            #print(possible_mask)
            possible_choices=self.model[possible_mask].tolist()
            possible_weights=self.weights[possible_mask]
            #print(choice, possible_choices, possible_weights)
            if len(possible_weights)==0: choice=random.choices(self.model, weights=self.weights)[0][1:]
            else: choice=random.choices(possible_choices, weights=possible_weights)[0][1:]
            generated.append(choice[-1])
        return generated





def text2words(text):
    """Returns 1D list individual words, all punctuation marks are also considered separate words."""
    assert isinstance(text, str), f"You should pass string to text2words function, not {type(text)}"
    while '  ' in text: text=text.replace('  ', ' ')
    text=text.replace('... ', ' ...')
    text=text.replace('. ', ' . ')
    text=text.replace(' ...', ' ... ')
    for character in ',!?:;':
        text=text.replace(character, f' {character}')
    for character in "'`/()[]{}\"\\":
        text=text.replace(character, f' {character} ')
    while '  ' in text: text=text.replace('  ', ' ')
    return text.split(' ')

def _get_type(data0):
    """call with data[0] to determine type of data"""
    if isinstance(data0, list) or isinstance(data0, np.ndarray):
        if ( isinstance(data0[0], int) or isinstance(data0[0], float) ):
            return len(data0) # this number of numbers per output
        if isinstance(data0[0], list): return np.asarray(data0).shape
        if isinstance(data0[0], np.ndarray): return data0.shape # multidimensional array
    return type(data0)

class dataset:
    def __init__(self, data=None):
        self.data = []
        self.length = 0
        self._data_is_array = False
        if data is not None: self.add(data)

    def __str__(self):
        output = f'{self.length} data points'
        if self.length > 0: output += f' of {type(self.data[0])} type.'
        if isinstance(self.data[0], list): 
            output += f'\nShape of the first sample: '
            try: output += f'{np.asarray(self.data[0]).shape}'
            except Exception as e: 
                print(e)
                output += f'non-homogenous of len = {len(self.data[0])}'
        if isinstance(self.data[0], np.ndarray): output += f'\nShape of the first sample: {self.data[0].shape}'
        if isinstance(self.data[0], str): output += f' length of the first sample: {len(self.data[0])}'

    def _toarray(self):
        if not self._data_is_array: 
            self.data = np.asarray(self.data)
            self._data_is_array = True

    def _tolist(self):
        if self._data_is_array: 
            self.data = self.data.tolist()
            self._data_is_array = False

    def __getitem__(self, val):
        return self.data[val]

    def add(self, data, single: bool = False):
        """Appends data to the dataset. 
        
        If single is False, data is treated as a list of individual data points. True - data is a single data point."""
        self._tolist()
        if self.data == []: self.data_type = _get_type(data[0])
        if not single: 
            self.data.extend(data)
            self.length += len(data)
        else: 
            self.data.append(data)
            self.length += 1
    
    def plot(self, plot_type = None):
        """Plots data. If plot_type is None, it is determined automatically from data shape."""
        self._toarray()
        if self.data_type == 2: 
            plt.scatter(x = self.data.T[0], y = self.data.T[1])
            plt.xlabel('features')
            plt.ylabel('targets')
            plt.show()

    def regression_linear(self):
        pass

    def squared_error_cost_function(self, w, b):
        """commonly used cost function for regression, expressed as a line: y=wx+b. For each datapoint x it calculates y and compares to actual y. The differences are squared and their total sum is divided by length/2 (/2 is for convenience later)"""
        self._toarray()
        # formula is sum( ((w * x + b) - y) ** 2 ) / (len*2)
        return np.sum(((w * self.data.T[0] + b) - self.data.T[1])**2) / (2 * self.length)

    def squared_error_single(self, i, w, b):
        if isinstance(i, int):
            x = self.data[i][0]
            y = self.data[i][1]
        else: 
            x = i[0]
            y = i[1]
        return ((w * x + b) - y) ** 2

    def squared_error_cost_function_alt(self, w, b):
        error=0
        for i in self.data:
            error += self.squared_error_single(i, w, b)
        return error / (2 * self.length)
    
    def tests(self):
        if self.length != len(self.data): print(f'self.length != len(self.data), {self.length} != {len(self.data)}')
    
