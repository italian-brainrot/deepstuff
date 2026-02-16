from timeit import timeit
import random
print(timeit(lambda: random.random(), number=1000000))
print(timeit(lambda: random.uniform(0, 1), number=1000000))
print(timeit(lambda: random.randrange(0, 10), number=1000000))
print(timeit(lambda: random.choice([0,1]), number=1000000))