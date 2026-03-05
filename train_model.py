# Add this to your MedicalScreeningEngine.__init__ method
def __init__(self, model_path='medical_model.pkl', scaler_path='scaler.pkl'):
    self.scaler = StandardScaler()
    self.model = None
    # ... other initializations ...
    
    # Try to load pre-trained model
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        self.load_model(model_path, scaler_path)
    else:
        self.train_model()  # Fallback to synthetic training

def load_model(self, model_path, scaler_path):
    """Load pre-trained model"""
    import joblib
    self.model = joblib.load(model_path)
    self.scaler = joblib.load(scaler_path)
    print(f"✅ Loaded pre-trained model from {model_path}")