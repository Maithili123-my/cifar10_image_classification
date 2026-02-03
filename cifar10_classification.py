import tensorflow as tf
from tensorflow.keras import  datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np

#load dataset
(x_train,y_train),(x_test,y_test) = datasets.cifar10.load_data()

#normalize pixel values
x_train,x_test = x_train/255.0,x_test/255.0

#class labels
class_names = ['Airplane','Automobile', 'Bird','Cat', 'Deer', 'Dog','Frog','Horse','Ship','Truck']

#Build CNN model
model = models.Sequential