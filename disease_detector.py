# disease_detector.py
import tensorflow as tf
import numpy as np
from PIL import Image
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# ============================================
# MALARIA DETECTOR
# ============================================
class MalariaDetector:
    def __init__(self):
        self.img_size = 128
        self.model = None
        self.threshold = 0.5
        model_path = os.path.join(MODELS_DIR, 'malaria_model.h5')
        
        print(f"[Malaria] Loading model from: {model_path}")
        
        if os.path.exists(model_path):
            try:
                self.model = tf.keras.models.load_model(model_path, compile=False)
                print(f"[Malaria] Model loaded! Input shape: {self.model.input_shape}")
                print(f"[Malaria] Detection threshold: {self.threshold}")
            except Exception as e:
                print(f"[Malaria] Error: {e}")
                self.model = None
        else:
            print(f"[Malaria] Model not found at {model_path}")
    
    def predict(self, image_path):
        if self.model is None:
            return {
                'detected': False,
                'confidence': 0.0,
                'message': 'Malaria model not loaded',
                'error': True
            }
        
        try:
            if not os.path.exists(image_path):
                return {
                    'detected': False,
                    'confidence': 0.0,
                    'message': f'Image not found: {image_path}',
                    'error': True
                }
            
            img = Image.open(image_path).convert('RGB')
            img = img.resize((self.img_size, self.img_size))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            prediction = self.model.predict(img_array, verbose=0)[0][0]
            prediction = float(prediction)
            print(f"[Malaria] Raw prediction: {prediction:.4f}")
            
            if prediction < self.threshold:
                confidence = float((1 - prediction) * 100)
                return {
                    'detected': True,
                    'confidence': confidence,
                    'message': 'Malaria detected (Parasitized) - Please consult a doctor immediately',
                    'raw_prediction': prediction,
                    'error': False
                }
            else:
                confidence = float(prediction * 100)
                return {
                    'detected': False,
                    'confidence': confidence,
                    'message': 'No malaria detected - Normal result',
                    'raw_prediction': prediction,
                    'error': False
                }
        except Exception as e:
            print(f"[Malaria] Prediction error: {e}")
            return {
                'detected': False,
                'confidence': 0.0,
                'message': f'Error: {e}',
                'error': True
            }


# ============================================
# LEUKEMIA DETECTOR
# ============================================
class LeukemiaDetector:
    def __init__(self):
        self.img_size = 224
        self.model = None
        self.threshold = 0.52
        
        class CompatibleDense(tf.keras.layers.Dense):
            def __init__(self, *args, **kwargs):
                kwargs.pop('quantization_config', None)
                super().__init__(*args, **kwargs)
        
        custom_objects = {'CompatibleDense': CompatibleDense}
        
        possible_names = [
            'leukemia_model_compatible.h5',
            'leukemia_model_final.h5',
            'leukemia_model.h5'
        ]
        
        model_path = None
        for name in possible_names:
            path = os.path.join(MODELS_DIR, name)
            print(f"[Leukemia] Checking: {path}")
            if os.path.exists(path):
                model_path = path
                print(f"[Leukemia] Found: {model_path}")
                break
        
        print(f"[Leukemia] Loading model from: {model_path}")
        
        if model_path and os.path.exists(model_path):
            try:
                self.model = tf.keras.models.load_model(
                    model_path,
                    compile=False,
                    custom_objects=custom_objects
                )
                print(f"[Leukemia] Model loaded! Input shape: {self.model.input_shape}")
                print(f"[Leukemia] Output shape: {self.model.output_shape}")
                print(f"[Leukemia] Detection threshold: {self.threshold}")
                print(f"[Leukemia] Note: Score > {self.threshold} = NORMAL, Score < {self.threshold} = LEUKEMIA")
            except Exception as e:
                print(f"[Leukemia] Error loading model: {e}")
                self.model = None
        else:
            print(f"[Leukemia] Model not found in {MODELS_DIR}")
            self.model = None
    
    def predict(self, image_path):
        if self.model is None:
            return {
                'detected': False,
                'confidence': 0.0,
                'message': 'Leukemia model not available',
                'error': True
            }
        
        try:
            if not os.path.exists(image_path):
                return {
                    'detected': False,
                    'confidence': 0.0,
                    'message': f'Image not found: {image_path}',
                    'error': True
                }
            
            img = Image.open(image_path).convert('RGB')
            img = img.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            prediction = self.model.predict(img_array, verbose=0)[0][0]
            prediction = float(prediction)
            print(f"[Leukemia] Raw prediction: {prediction:.4f}")
            
            if prediction > self.threshold:
                confidence = float(prediction * 100)
                return {
                    'detected': False,
                    'confidence': confidence,
                    'message': 'No leukemia detected - Normal result',
                    'raw_prediction': prediction,
                    'error': False
                }
            else:
                confidence = float((1 - prediction) * 100)
                return {
                    'detected': True,
                    'confidence': confidence,
                    'message': 'Leukemia (ALL) detected - Please consult a hematologist immediately',
                    'raw_prediction': prediction,
                    'error': False
                }
        except Exception as e:
            print(f"[Leukemia] Prediction error: {e}")
            return {
                'detected': False,
                'confidence': 0.0,
                'message': f'Error: {e}',
                'error': True
            }


# ============================================
# SICKLE CELL DETECTOR (FIXED - Higher Threshold)
# ============================================
class SickleCellDetector:
    def __init__(self):
        self.img_size = 128
        self.model = None
        self.threshold = 0.45
        
        # Use .keras format - NO quantization issues!
        model_path = os.path.join(MODELS_DIR, 'sickle_cell_model.keras')
        
        print(f"[Sickle Cell] Loading model from: {model_path}")
        
        if os.path.exists(model_path):
            try:
                self.model = tf.keras.models.load_model(model_path, compile=False)
                print(f"[Sickle Cell] Model loaded! Input shape: {self.model.input_shape}")
                print(f"[Sickle Cell] Output shape: {self.model.output_shape}")
                print(f"[Sickle Cell] Detection threshold: {self.threshold}")
            except Exception as e:
                print(f"[Sickle Cell] Error: {e}")
                self.model = None
        else:
            print(f"[Sickle Cell] Model not found")
            self.model = None# CREATE INSTANCES
# ============================================
malaria_detector = MalariaDetector()
leukemia_detector = LeukemiaDetector()
sickle_cell_detector = SickleCellDetector()


# ============================================
# TEST FUNCTION
# ============================================
def test_detectors():
    print("\n" + "="*60)
    print("DETECTOR STATUS")
    print("="*60)
    
    if malaria_detector.model:
        print(f"✓ Malaria Detector: LOADED")
        print(f"  - Input size: {malaria_detector.img_size}x{malaria_detector.img_size}")
        print(f"  - Threshold: {malaria_detector.threshold}")
    else:
        print(f"✗ Malaria Detector: NOT LOADED")
    
    if leukemia_detector.model:
        print(f"✓ Leukemia Detector: LOADED")
        print(f"  - Input size: {leukemia_detector.img_size}x{leukemia_detector.img_size}")
        print(f"  - Threshold: {leukemia_detector.threshold}")
        print(f"  - Interpretation: Score > {leukemia_detector.threshold} = NORMAL")
    else:
        print(f"✗ Leukemia Detector: NOT LOADED")
    
    if sickle_cell_detector.model:
        print(f"✓ Sickle Cell Detector: LOADED")
        print(f"  - Input size: {sickle_cell_detector.img_size}x{sickle_cell_detector.img_size}")
        print(f"  - Threshold: {sickle_cell_detector.threshold} (CONSERVATIVE)")
        print(f"  - Interpretation: Score > {sickle_cell_detector.threshold} = SICKLE CELL")
    else:
        print(f"✗ Sickle Cell Detector: NOT LOADED")
    
    print("="*60)


# ============================================
# QUICK PREDICTION TEST
# ============================================
def quick_test(image_path):
    print("\n" + "="*60)
    print("QUICK DETECTION TEST")
    print("="*60)
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    print(f"Testing image: {image_path}\n")
    
    print("--- MALARIA DETECTION ---")
    malaria_result = malaria_detector.predict(image_path)
    if not malaria_result.get('error', False):
        print(f"  Result: {'MALARIA DETECTED' if malaria_result['detected'] else 'NO MALARIA'}")
        print(f"  Confidence: {malaria_result['confidence']:.1f}%")
        print(f"  Message: {malaria_result['message']}")
    else:
        print(f"  Error: {malaria_result['message']}")
    
    print("\n--- LEUKEMIA DETECTION ---")
    leukemia_result = leukemia_detector.predict(image_path)
    if not leukemia_result.get('error', False):
        print(f"  Result: {'LEUKEMIA DETECTED' if leukemia_result['detected'] else 'NO LEUKEMIA'}")
        print(f"  Confidence: {leukemia_result['confidence']:.1f}%")
        print(f"  Raw Score: {leukemia_result.get('raw_prediction', 0):.4f}")
        print(f"  Message: {leukemia_result['message']}")
    else:
        print(f"  Error: {leukemia_result['message']}")
    
    print("\n--- SICKLE CELL DETECTION ---")
    sickle_result = sickle_cell_detector.predict(image_path)
    if not sickle_result.get('error', False):
        print(f"  Result: {'SICKLE CELL DETECTED' if sickle_result['detected'] else 'NO SICKLE CELL'}")
        print(f"  Confidence: {sickle_result['confidence']:.1f}%")
        print(f"  Raw Score: {sickle_result.get('raw_prediction', 0):.4f}")
        print(f"  Message: {sickle_result['message']}")
    else:
        print(f"  Error: {sickle_result['message']}")
    
    print("="*60)


if __name__ == "__main__":
    test_detectors()
    import sys
    if len(sys.argv) > 1:
        quick_test(sys.argv[1])