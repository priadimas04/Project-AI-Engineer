# === model_training.py (versi final lengkap) ===
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt
import numpy as np
import os

# === 1. Tentukan folder dataset ===
train_dir = 'dataset/train'
test_dir = 'dataset/test'

# === 2. Load dataset ===
img_height, img_width = 180, 180
batch_size = 32

train_ds = image_dataset_from_directory(
    train_dir,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=True
)

test_ds = image_dataset_from_directory(
    test_dir,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# Simpan nama kelas sebelum dataset di-map
class_names = train_ds.class_names
num_classes = len(class_names)
print("Kelas yang terdeteksi:", class_names)

# === 3. Normalisasi pixel ===
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# === 4. Membangun model CNN sederhana ===
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(img_height, img_width, 3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

# === 5. Kompilasi model ===
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# === 6. Training model ===
epochs = 10
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=epochs
)

# === 7. Evaluasi model ===
loss, accuracy = model.evaluate(test_ds)
print(f'\nAkurasi Uji: {accuracy*100:.2f}%')

# === 7b. Menampilkan contoh hasil prediksi ===
for images, labels in test_ds.take(1):
    predictions = model.predict(images)
    predicted_labels = np.argmax(predictions, axis=1)

    plt.figure(figsize=(12, 8))
    for i in range(9):  # tampilkan 9 gambar pertama
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        true_label = class_names[labels[i]]
        pred_label = class_names[predicted_labels[i]]
        color = "green" if true_label == pred_label else "red"
        plt.title(f"Pred: {pred_label}\nTrue: {true_label}", color=color, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.show()
    break

# === 8. Visualisasi hasil training ===
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('Akurasi')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('Loss')

plt.show()

# === 9. Simpan model ===
model.save('model_cattle_classification.h5')
print("Model berhasil disimpan sebagai model_cattle_classification.h5")

# === 10. Visualisasi contoh hasil prediksi ===
import numpy as np

plt.figure(figsize=(10, 10))
for images, labels in test_ds.take(1):  # Ambil 1 batch dari test dataset
    predictions = model.predict(images)
    predicted_labels = np.argmax(predictions, axis=1)
    
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        img = images[i].numpy()  # ubah tensor ke numpy
        plt.imshow(np.clip(img, 0, 1))  # pastikan dalam rentang [0,1]
        color = "green" if predicted_labels[i] == labels[i] else "red"
        plt.title(
            f"Pred: {class_names[predicted_labels[i]]}\nTrue: {class_names[labels[i]]}",
            color=color, fontsize=8
        )
        plt.axis("off")
plt.tight_layout()
plt.show()
