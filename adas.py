
import cv2,numpy as np
import matplotlib.pyplot
from PIL import Image
image = 'cow.jfif'
pic = cv2.imread("cow.jfif")
pic = pic[:,:,0] #taking just one channel

count_non_zero = np.sum(pic==255, axis = 1)


matplotlib.pyplot.plot(count_non_zero).show()