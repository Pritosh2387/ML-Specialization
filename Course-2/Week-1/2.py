import tensorflow as tf
import numpy as np
x = np.array([[200.0,17.0]])
layer_1 = tf.keras.layers.Dense(units=3,activation='sigmoid')
a1 = layer_1(x)
print(a1)