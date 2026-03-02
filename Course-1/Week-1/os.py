import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" 
import tensorflow as tf
print("\n===== TensorFlow Test Started =====")
print("TensorFlow version:", tf.__version__)
# Create a simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation='relu', input_shape=(10,)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1)
])
print("\nModel Summary:")
model.summary()
import numpy as np
X = np.random.rand(5, 10)
y = np.random.rand(5, 1)
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=1)
print("\n===== Test Completed Successfully =====")