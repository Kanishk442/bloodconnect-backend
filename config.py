# config.py
import os

class Config:
    SECRET_KEY = 'your-secret-key-change-in-production-2026'
    JWT_SECRET_KEY = 'jwt-secret-key-change-in-production'
    
    # MySQL Configuration
    MYSQL_HOST = 'localhost'
    MYSQL_USER = 'root'
    MYSQL_PASSWORD = ''
    MYSQL_DATABASE = 'bloodconnect'
    
    # File Upload
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
    
    # ML Model
    MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'blood_cell_classifier_best.h5')
    
    # Create upload folder if not exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)