# Week 2: train the voice command model (run in the same Colab notebook as week 1)
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# 1. Load the data saved in week 1
data = np.load("voice_data.npz")
words = data["words"]
x_train, y_train = data["x_train"], data["y_train"]
x_val, y_val = data["x_val"], data["y_val"]
x_test, y_test = data["x_test"], data["y_test"]

# 2. Learn the average and spread of the training data, to scale the input
resize = layers.Resizing(32, 32)  # smaller picture = faster training
normalize = layers.Normalization()
normalize.adapt(tf.data.Dataset.from_tensor_slices(x_train).batch(256).map(resize))

# 3. A small CNN
model = tf.keras.Sequential([
    layers.Input(shape=x_train.shape[1:]),
    resize,
    normalize,
    layers.Conv2D(32, 3, activation="relu"),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(words), activation="softmax"),
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 4. Train, and stop early when validation loss stops improving
model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=20,
    batch_size=64,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
)

# 5. Test on voices the model has never heard
_, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {accuracy * 100:.1f}%")

# 6. Confusion matrix: which words get mixed up
pred = model.predict(x_test, verbose=0).argmax(axis=1)
matrix = tf.math.confusion_matrix(y_test, pred).numpy()
plt.imshow(matrix, cmap="Blues")
plt.xticks(range(len(words)), words)
plt.yticks(range(len(words)), words)
plt.xlabel("Predicted word")
plt.ylabel("Actual word")
for i in range(len(words)):
    for j in range(len(words)):
        color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
        plt.text(j, i, matrix[i, j], ha="center", va="center", color=color)
plt.savefig("confusion_matrix.png")
plt.show()

# 7. Save the model for week 3
model.save("voice_model.keras")
