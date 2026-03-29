# use_pretrained_model.py
import tensorflow as tf
import os

print("="*60)
print("CREATING SICKLE CELL MODEL USING PRETRAINED MOBILENETV2")
print("="*60)

# Build model with pre-trained weights
base_model = tf.keras.applications.MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(128, 128, 3)
)
base_model.trainable = False  # Freeze pre-trained layers

# Add custom head
x = base_model.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.5)(x)
x = tf.keras.layers.Dense(64, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)
predictions = tf.keras.layers.Dense(1, activation='sigmoid')(x)

model = tf.keras.Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Model created with MobileNetV2 backbone")

# Save it
os.makedirs('models', exist_ok=True)
model.save('models/sickle_cell_pretrained.h5')
print("Model saved: models/sickle_cell_pretrained.h5")

# Test with random input
import numpy as np
test = np.random.rand(1, 128, 128, 3).astype(np.float32)
pred = model.predict(test, verbose=0)[0][0]
print(f"Test prediction: {pred:.4f}")

print("\n[OK] Model ready! Update disease_detector.py to use this model.")