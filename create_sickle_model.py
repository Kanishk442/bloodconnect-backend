# recreate_model.py
import tensorflow as tf
import os

print("="*60)
print("RECREATING SICKLE CELL MODEL")
print("="*60)

# Create model architecture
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

print("[OK] Model architecture created")

# Check for weights file
weights_paths = [
    r'D:\BloodConnect\backend\models\sickle_cell_weights.weights.h5',
    r'D:\BloodConnect\backend\sickle_cell_weights.weights.h5',
    r'D:\BloodConnect\backend\models\sickle_cell_weights.h5',
]

weights_file = None
for path in weights_paths:
    if os.path.exists(path):
        weights_file = path
        break

if weights_file:
    print(f"\nLoading weights from: {weights_file}")
    model.load_weights(weights_file)
    print("[OK] Weights loaded!")
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model.save('models/sickle_cell_model_working.h5')
    print("\n[OK] Model saved to: models/sickle_cell_model_working.h5")
    
    # Verify
    import numpy as np
    test = np.random.rand(1, 128, 128, 3).astype(np.float32)
    pred = model.predict(test, verbose=0)[0][0]
    print(f"Test prediction: {pred:.4f}")
    
else:
    print("\n[ERROR] Weights file not found!")
    print("Looking for:")
    for path in weights_paths:
        print(f"  - {path}")