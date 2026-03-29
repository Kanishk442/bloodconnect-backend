# fix_sickle_cell_final.py
import tensorflow as tf
import os

print("="*60)
print("FIXING SICKLE CELL MODEL - FINAL")
print("="*60)

# Define the custom layer that ignores quantization_config
class CompatibleDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

# Register custom objects
custom_objects = {'CompatibleDense': CompatibleDense}

model_path = 'models/sickle_cell_model.h5'
fixed_path = 'models/sickle_cell_model_clean.h5'

if not os.path.exists(model_path):
    print(f"[ERROR] Model not found at {model_path}")
    exit(1)

print(f"\n[INFO] Loading model with custom objects...")

try:
    # Load with custom objects
    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects=custom_objects
    )
    print("[OK] Model loaded successfully!")
    print(f"   Input shape: {model.input_shape}")
    print(f"   Output shape: {model.output_shape}")
    
    # Save a clean version without custom layers
    model.save(fixed_path)
    print(f"\n[OK] Saved clean model to: {fixed_path}")
    
    # Remove old and rename clean version
    os.remove(model_path)
    os.rename(fixed_path, model_path)
    print("[OK] Replaced original with clean version!")
    
    # Verify it loads without custom objects
    print("\n[INFO] Verifying compatibility...")
    test_model = tf.keras.models.load_model(model_path, compile=False)
    print("[OK] Clean model loads successfully without custom objects!")
    
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()