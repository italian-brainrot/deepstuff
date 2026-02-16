import deepstuff
data = deepstuff.dataset([[1,1],[2,2],[3,3],[4,4]])
#data.plot()
print(data.squared_error_cost_function_alt(w=2, b=0))
print(data.squared_error_cost_function(w=2, b=0))