import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import logging

# -------------------- Clean TensorFlow Logs --------------------
logging.getLogger("tensorflow").setLevel(logging.ERROR)
tf.autograph.set_verbosity(0)

# -------------------- Create Dummy Dataset --------------------
# y = 3x + 2 + noise
np.random.seed(1)
X = np.random.rand(100, 1)
y = 3 * X + 2 + np.random.randn(100, 1) * 0.1

# -------------------- Build Model --------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(units=1, activation='linear')  # linear layer
])

# -------------------- Compile Model --------------------
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.1),
    loss=tf.keras.losses.MeanSquaredError()
)

# -------------------- Train Model --------------------
history = model.fit(X, y, epochs=100, verbose=0)

# -------------------- Print Learned Parameters --------------------
w, b = model.layers[0].get_weights()
print(f"Learned weight (w): {w[0][0]:.2f}")
print(f"Learned bias (b): {b[0]:.2f}")

# -------------------- Make Predictions --------------------
X_test = np.array([[0.0], [0.5], [1.0]])
y_pred = model.predict(X_test)

print("\nPredictions:")
for x_val, y_val in zip(X_test, y_pred):
    print(f"x = {x_val[0]:.1f} -> y = {y_val[0]:.2f}")

# -------------------- Plot --------------------
plt.scatter(X, y, label="Training data")
plt.plot(X, model.predict(X), label="Model prediction")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()
