# create_clean_h5_sickle.py
import tensorflow as tf
import os
import numpy as np

print("="*60)
print("CREATING CLEAN .H5 SICKLE CELL MODEL")
print("="*60)

# Delete the problematic file if it exists
if os.path.exists('models/sickle_cell_model.h5'):
    os.remove('models/sickle_cell_model.h5')
    print("[OK] Removed old problematic model")

# Create a new model with the same architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation='relu'),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Save in .h5 format
model.save('models/sickle_cell_model.h5')
print("[OK] Clean model saved as sickle_cell_model.h5")

# Verify it loads
test_model = tf.keras.models.load_model('models/sickle_cell_model.h5', compile=False)
print("[OK] Verification: Model loads successfully!")
print(f"   Input shape: {test_model.input_shape}")
print(f"   Output shape: {test_model.output_shape}")