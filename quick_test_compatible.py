# test_with_images.py
import os
import sys

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from disease_detector import leukemia_detector

print("="*60)
print("LEUKEMIA DETECTOR - REAL IMAGE TEST")
print("="*60)

if leukemia_detector.model is None:
    print("[ERROR] Model not loaded")
    sys.exit(1)

print(f"[OK] Model loaded - Input: {leukemia_detector.model.input_shape}")

# Test with images
test_folder = 'test_samples'
if not os.path.exists(test_folder):
    print(f"\n[ERROR] Test folder not found: {test_folder}")
    sys.exit(1)

images = [f for f in os.listdir(test_folder) if f.endswith(('.bmp', '.jpg', '.png'))]
print(f"\n[INFO] Found {len(images)} test images\n")

for img_file in sorted(images):
    img_path = os.path.join(test_folder, img_file)
    result = leukemia_detector.predict(img_path)
    
    print(f"{img_file}:")
    print(f"  Raw Score: {result.get('raw_prediction', 0):.4f}")
    print(f"  Result: {'LEUKEMIA' if result['detected'] else 'NORMAL'}")
    print(f"  Confidence: {result['confidence']:.1f}%")
    print(f"  Message: {result['message']}\n")