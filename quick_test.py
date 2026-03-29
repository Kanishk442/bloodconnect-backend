# quick_test.py
import os
import sys

# Set path
backend_dir = r"D:\BloodConnect\backend"
sys.path.insert(0, backend_dir)

from disease_detector import leukemia_detector

print("="*60)
print("QUICK LEUKEMIA TEST")
print("="*60)

if leukemia_detector.model is None:
    print("[ERROR] Model not loaded")
    sys.exit(1)

print(f"[OK] Model loaded\n")

# Test folder
test_folder = r"D:\BloodConnect\backend\test_samples"

print(f"Testing images in: {test_folder}")

if not os.path.exists(test_folder):
    print(f"[ERROR] Folder not found: {test_folder}")
    sys.exit(1)

# Get images
images = [f for f in os.listdir(test_folder) if f.endswith(('.bmp', '.jpg', '.png'))]
print(f"Found {len(images)} images\n")

for img in sorted(images)[:5]:  # Test first 5 images
    img_path = os.path.join(test_folder, img)
    print(f"\nTesting: {img}")
    result = leukemia_detector.predict(img_path)
    print(f"  Raw score: {result.get('raw_prediction', 0):.4f}")
    print(f"  Result: {'LEUKEMIA' if result['detected'] else 'NORMAL'}")
    print(f"  Confidence: {result['confidence']:.1f}%")