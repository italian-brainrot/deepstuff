import numpy
a=numpy.array([1,2,3,1,2,3,4,5,6,7,8,9,10,11])
word=3
length=len(a)
#shape=(word, int(length//word))
shape=(int(length//word), word)
length=numpy.prod(shape)
a=a[:length]
print(shape)
print(a)
a=a.reshape(shape)
print(a)
print(numpy.unique(a,axis=0, return_counts=True))