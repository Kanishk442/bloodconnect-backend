# create_compatible_model.py
import tensorflow as tf
import os

print("="*60)
print("CREATING COMPATIBLE LEUKEMIA MODEL")
print("="*60)

# Define the custom layer that ignores quantization_config
class CompatibleDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

custom_objects = {'Dense': CompatibleDense}  # Note: we're replacing Dense

original_path = 'models/leukemia_model_final.h5'
compatible_path = 'models/leukemia_model_compatible.h5'

if not os.path.exists(original_path):
    print(f"Original model not found at {original_path}")
    print("Available models:")
    for f in os.listdir('models'):
        if f.endswith('.h5'):
            print(f"  - {f}")
    exit(1)

print(f"\n[INFO] Loading original model with custom objects: {original_path}")

try:
    # Load with custom_objects that override Dense
    model = tf.keras.models.load_model(
        original_path,
        compile=False,
        custom_objects=custom_objects
    )
    print("[OK] Original model loaded!")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    
    # Save the model (without quantization issues)
    model.save(compatible_path)
    print(f"\n[OK] Saved compatible model to: {compatible_path}")
    
    # Verify it loads without custom objects
    print("\n[INFO] Verifying compatibility...")
    test_model = tf.keras.models.load_model(compatible_path, compile=False)
    print("[OK] Compatible model loads successfully without custom objects!")
    
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()