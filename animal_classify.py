
""" Animal Classification project implementation......  """

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore
import numpy as np
import matplotlib.pyplot as plt


def dataset_split():

    img_height, img_width = 128, 128

    datagen = ImageDataGenerator(
        rescale = 1./255,
        validation_split = 0.2
    )


    train = datagen.flow_from_directory(
            'dataset/',
            target_size = (img_height, img_width),
            class_mode = 'categorical',
            batch_size = 32,
            subset = 'training'
    )

    test = datagen.flow_from_directory(
            'dataset/',
            target_size = (img_height, img_width),
            class_mode = 'categorical',
            batch_size = 32,
            subset = 'validation'
    )


    return train, test



train, test = dataset_split()

model = tf.keras.Sequential([
    tf.keras.layers.InputLayer(shape=(128,128,3)),
    tf.keras.layers.Conv2D(64, (3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128,(3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(len(train.class_indices), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train,
    epochs=10,
    validation_data=test,
    verbose=1
)

print("Model trained and saved successfully...")

"""
if we want to print the plot then remove the multiline comments..
# Plotting training and validation accuracy and loss

accuracy = history.history['accuracy']

val_accuracy = history.history['val_accuracy'] 
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(10)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, accuracy, label='Training Accuracy')
plt.plot(epochs_range, val_accuracy, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')  
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()

"""

# Prediction by taking the example cat.jpeg image..

img = image.load_img('cat.jpeg',target_size=(128,128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions, axis=1)

class_names = list(train.class_indices.keys())
print(f"Predicted class: {class_names[predicted_class[0]]}")

plt.imshow(img)
plt.title(f"Predicted class: {class_names[predicted_class[0]]}")
plt.axis('off')
plt.show()





