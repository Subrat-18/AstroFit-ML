from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import os
import csv
import json
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Initialize FastAPI app
app = FastAPI(
    title="Pre-Flight Medical Screening API",
    description="AI-Powered Health Assessment for Astronaut Candidates",
    version="1.0.0"
)

# Pydantic models for request/response
class MedicalData(BaseModel):
    resting_heart_rate: float = Field(70, ge=40, le=120, description="Resting heart rate in bpm")
    blood_pressure_sys: float = Field(120, ge=70, le=200, description="Systolic blood pressure in mmHg")
    blood_pressure_dia: float = Field(80, ge=40, le=130, description="Diastolic blood pressure in mmHg")
    vo2_max: float = Field(45, ge=25, le=70, description="VO2 max in ml/kg/min")
    body_fat_percent: float = Field(20, ge=5, le=45, description="Body fat percentage")
    bone_density: float = Field(1.2, ge=0.5, le=2.0, description="Bone density in g/cm²")
    hemoglobin: float = Field(14, ge=8, le=20, description="Hemoglobin in g/dL")
    vitamin_d: float = Field(30, ge=5, le=100, description="Vitamin D in ng/mL")
    cholesterol: float = Field(190, ge=100, le=400, description="Cholesterol in mg/dL")
    fasting_glucose: float = Field(90, ge=50, le=300, description="Fasting glucose in mg/dL")
    ecg_normal: int = Field(1, ge=0, le=1, description="ECG normal (1) or abnormal (0)")
    
    @validator('ecg_normal')
    def validate_ecg(cls, v):
        if v not in [0, 1]:
            raise ValueError('ECG must be 0 (abnormal) or 1 (normal)')
        return v

class PatientInfo(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="Patient name")
    medical_data: MedicalData

class ScreeningResponse(BaseModel):
    patient_name: str
    cleared: bool
    confidence: float
    clearance_probability: float
    health_score: float
    risk_level: str
    critical_issues: int
    moderate_issues: int
    parameter_details: List[Dict[str, Any]]
    risks: List[str]
    recommendations: List[str]
    timestamp: datetime

class StatisticsResponse(BaseModel):
    total_screenings: int
    cleared_count: int
    not_cleared_count: int
    clearance_rate: float
    average_health_score: Optional[float]
    risk_factor_distribution: Dict[str, int]

class FeatureImportance(BaseModel):
    feature: str
    importance: float
    name: str

class ModelPerformance(BaseModel):
    training_accuracy: float
    cv_score_mean: float
    cv_score_std: float
    feature_importance: List[FeatureImportance]
    model_params: Dict[str, Any]

# Medical Screening Engine Class
class MedicalScreeningEngine:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.training_accuracy = 0
        self.cv_scores = None
        self.feature_importance = None
        self.feature_names = [
            'resting_heart_rate', 'blood_pressure_sys', 'blood_pressure_dia',
            'vo2_max', 'body_fat_percent', 'bone_density', 'hemoglobin',
            'vitamin_d', 'cholesterol', 'fasting_glucose', 'ecg_normal'
        ]
        
        # Define normal ranges
        self.normal_ranges = {
            'resting_heart_rate': {
                'min': 60, 'max': 80, 'unit': 'bpm', 
                'name': 'Resting Heart Rate',
                'critical': {'min': 45, 'max': 100}
            },
            'blood_pressure_sys': {
                'min': 90, 'max': 129, 'unit': 'mmHg', 
                'name': 'Systolic BP',
                'critical': {'min': 80, 'max': 160}
            },
            'blood_pressure_dia': {
                'min': 60, 'max': 84, 'unit': 'mmHg', 
                'name': 'Diastolic BP',
                'critical': {'min': 50, 'max': 100}
            },
            'vo2_max': {
                'min': 35, 'max': 60, 'unit': 'ml/kg/min', 
                'name': 'VO2 Max',
                'critical': {'min': 25, 'max': 70}
            },
            'body_fat_percent': {
                'min': 10, 'max': 22, 'unit': '%', 
                'name': 'Body Fat',
                'critical': {'min': 8, 'max': 35}
            },
            'bone_density': {
                'min': 0.9, 'max': 1.5, 'unit': 'g/cm²', 
                'name': 'Bone Density',
                'critical': {'min': 0.8, 'max': 1.8}
            },
            'hemoglobin': {
                'min': 12, 'max': 17, 'unit': 'g/dL', 
                'name': 'Hemoglobin',
                'critical': {'min': 10, 'max': 18}
            },
            'vitamin_d': {
                'min': 20, 'max': 50, 'unit': 'ng/mL', 
                'name': 'Vitamin D',
                'critical': {'min': 10, 'max': 60}
            },
            'cholesterol': {
                'min': 120, 'max': 199, 'unit': 'mg/dL', 
                'name': 'Cholesterol',
                'critical': {'min': 120, 'max': 280}
            },
            'fasting_glucose': {
                'min': 70, 'max': 99, 'unit': 'mg/dL', 
                'name': 'Fasting Glucose',
                'critical': {'min': 65, 'max': 140}
            },
            'ecg_normal': {
                'name': 'ECG',
                'options': {1: 'Normal', 0: 'Abnormal'}
            }
        }
        
        # Train the model
        self.train_model()
    
    def generate_realistic_data(self, n_samples):
        """Generate correlated medical data for training"""
        np.random.seed(42)
        
        hr = np.random.normal(70, 10, n_samples)
        hr = np.clip(hr, 45, 100)
        
        bp_sys = 80 + 0.5 * hr + np.random.normal(0, 8, n_samples)
        bp_sys = np.clip(bp_sys, 90, 180)
        bp_dia = 50 + 0.3 * hr + np.random.normal(0, 6, n_samples)
        bp_dia = np.clip(bp_dia, 60, 110)
        
        body_fat = np.random.normal(20, 5, n_samples)
        body_fat = np.clip(body_fat, 8, 35)
        
        vo2_max = 60 - 0.5 * body_fat + np.random.normal(0, 5, n_samples)
        vo2_max = np.clip(vo2_max, 25, 70)
        
        bone_density = 1.2 - 0.01 * (body_fat - 20) + np.random.normal(0, 0.15, n_samples)
        bone_density = np.clip(bone_density, 0.8, 1.8)
        
        hemoglobin = 14 - 0.1 * (body_fat - 20) + np.random.normal(0, 1.5, n_samples)
        hemoglobin = np.clip(hemoglobin, 10, 18)
        
        vitamin_d = 35 - 0.5 * (body_fat - 20) + np.random.normal(0, 10, n_samples)
        vitamin_d = np.clip(vitamin_d, 10, 60)
        
        cholesterol = 160 + 1.5 * body_fat + np.random.normal(0, 20, n_samples)
        cholesterol = np.clip(cholesterol, 120, 280)
        
        glucose = 75 + 0.8 * body_fat + 0.1 * (cholesterol - 160) + np.random.normal(0, 8, n_samples)
        glucose = np.clip(glucose, 65, 140)
        
        ecg_prob = 0.95 - 0.3 * ((hr - 70)/30) - 0.2 * ((bp_sys - 120)/30)
        ecg_prob = np.clip(ecg_prob, 0.8, 0.98)
        ecg_normal = np.random.binomial(1, ecg_prob, n_samples)
        
        data = {
            'resting_heart_rate': hr,
            'blood_pressure_sys': bp_sys,
            'blood_pressure_dia': bp_dia,
            'vo2_max': vo2_max,
            'body_fat_percent': body_fat,
            'bone_density': bone_density,
            'hemoglobin': hemoglobin,
            'vitamin_d': vitamin_d,
            'cholesterol': cholesterol,
            'fasting_glucose': glucose,
            'ecg_normal': ecg_normal
        }
        
        return pd.DataFrame(data)
    
    def train_model(self):
        """Train the model with synthetic data"""
        n_samples = 5000
        df = self.generate_realistic_data(n_samples)
        
        # Calculate health score
        health_score = (
            (df['resting_heart_rate'].between(60, 80).astype(int) * 0.12) +
            ((df['blood_pressure_sys'] < 130) & (df['blood_pressure_dia'] < 85)).astype(int) * 0.15 +
            (df['vo2_max'] > 40).astype(int) * 0.15 +
            (df['body_fat_percent'].between(10, 20).astype(int) * 0.10) +
            (df['bone_density'] > 1.0).astype(int) * 0.10 +
            (df['hemoglobin'].between(12, 17).astype(int) * 0.10) +
            (df['vitamin_d'] > 20).astype(int) * 0.08 +
            (df['cholesterol'] < 200).astype(int) * 0.10 +
            (df['fasting_glucose'] < 100).astype(int) * 0.10 +
            (df['ecg_normal'] == 1).astype(int) * 0.10 +
            np.random.normal(0, 0.05, n_samples)
        )
        
        health_score = np.clip(health_score, 0, 1)
        df['medical_clearance'] = (health_score > 0.65).astype(int)
        
        X = df[self.feature_names]
        y = df['medical_clearance']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        self.training_accuracy = accuracy_score(y_test, y_pred)
        
        self.cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
        
        self.feature_importance = dict(zip(
            self.feature_names,
            self.model.feature_importances_
        ))
    
    def assess_patient(self, patient_data: dict) -> dict:
        """Assess patient and return results"""
        patient_df = pd.DataFrame([patient_data])
        patient_scaled = self.scaler.transform(patient_df[self.feature_names])
        
        prediction = self.model.predict(patient_scaled)[0]
        probabilities = self.model.predict_proba(patient_scaled)[0]
        
        risks = []
        optimal_count = 0
        parameter_status = []
        critical_issues = 0
        moderate_issues = 0
        
        for feature, value in patient_data.items():
            if feature in self.normal_ranges:
                if feature == 'ecg_normal':
                    is_normal = value == 1
                    if is_normal:
                        optimal_count += 1
                        status = '✅ Normal'
                    else:
                        risks.append("🔴 CRITICAL: Abnormal ECG detected")
                        critical_issues += 1
                        status = '❌ Abnormal'
                    
                    parameter_status.append({
                        'name': self.normal_ranges[feature]['name'],
                        'value': 'Normal' if is_normal else 'Abnormal',
                        'status': status,
                        'in_range': is_normal
                    })
                else:
                    ranges = self.normal_ranges[feature]
                    in_range = ranges['min'] <= value <= ranges['max']
                    
                    critical_range = ranges.get('critical', {})
                    in_critical = critical_range.get('min', 0) <= value <= critical_range.get('max', 999)
                    
                    if in_range:
                        optimal_count += 1
                        status = '✅ Optimal'
                    else:
                        if not in_critical:
                            if value < ranges['min']:
                                issue = f"Below optimal (↓ {ranges['min']} {ranges['unit']})"
                            else:
                                issue = f"Above optimal (↑ {ranges['max']} {ranges['unit']})"
                            moderate_issues += 1
                            status = f'⚠️  {issue}'
                        else:
                            if value < critical_range.get('min', 0):
                                issue = f"CRITICALLY LOW ({value} {ranges['unit']})"
                            else:
                                issue = f"CRITICALLY HIGH ({value} {ranges['unit']})"
                            risks.append(f"🔴 CRITICAL: {ranges['name']} - {issue}")
                            critical_issues += 1
                            status = f'❌ {issue}'
                    
                    parameter_status.append({
                        'name': ranges['name'],
                        'value': f"{value} {ranges['unit']}",
                        'status': status,
                        'in_range': in_range
                    })
        
        health_score = (optimal_count / len(self.feature_names)) * 100
        
        if critical_issues > 0:
            risk_level = "CRITICAL"
        elif moderate_issues > 2:
            risk_level = "HIGH"
        elif moderate_issues > 0:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"
        
        # Generate recommendations
        recommendations = []
        if not prediction or critical_issues > 0:
            if critical_issues > 0:
                recommendations.append("🚨 IMMEDIATE ACTION REQUIRED: Patient requires urgent medical evaluation")
                recommendations.append("Not cleared for any spaceflight activities")
            else:
                recommendations.append("Patient requires further medical evaluation")
                recommendations.append("Address identified issues before re-screening")
        else:
            if moderate_issues > 0:
                recommendations.append("Monitor identified issues during mission")
                recommendations.append("Schedule follow-up before launch")
                recommendations.append("Consider preventive measures for moderate issues")
            else:
                recommendations.append("Patient is fit for spaceflight")
                recommendations.append("Maintain regular health monitoring")
                recommendations.append("Continue current health regimen")
        
        return {
            'cleared': bool(prediction) and critical_issues == 0,
            'confidence': float(probabilities[prediction]),
            'clearance_probability': float(probabilities[1]),
            'health_score': health_score,
            'risks': risks,
            'critical_issues': critical_issues,
            'moderate_issues': moderate_issues,
            'parameter_details': parameter_status,
            'optimal_count': optimal_count,
            'total_parameters': len(self.feature_names),
            'risk_level': risk_level,
            'recommendations': recommendations
        }
    
    def get_feature_importance(self) -> List[dict]:
        """Get feature importance with friendly names"""
        return [
            {
                'feature': feature,
                'importance': float(importance),
                'name': self.normal_ranges.get(feature, {}).get('name', feature)
            }
            for feature, importance in self.feature_importance.items()
        ]
    
    def get_model_performance(self) -> dict:
        """Get model performance metrics"""
        return {
            'training_accuracy': float(self.training_accuracy),
            'cv_score_mean': float(self.cv_scores.mean()) if self.cv_scores is not None else 0,
            'cv_score_std': float(self.cv_scores.std()) if self.cv_scores is not None else 0,
            'feature_importance': self.get_feature_importance(),
            'model_params': {
                'n_estimators': self.model.n_estimators if self.model else 0,
                'max_depth': self.model.max_depth if self.model else 0,
                'min_samples_split': self.model.min_samples_split if self.model else 0,
                'min_samples_leaf': self.model.min_samples_leaf if self.model else 0
            }
        }

# Initialize the engine
print("Initializing Medical Screening Engine...")
engine = MedicalScreeningEngine()
print("Engine initialized successfully!")

# File paths for persistence
RESULTS_FILE = "screening_results.csv"
HISTORY_FILE = "patient_history.json"

# Helper functions for data persistence
def save_screening_result(patient_name: str, medical_data: dict, result: dict):
    """Save screening result to CSV"""
    try:
        file_exists = os.path.isfile(RESULTS_FILE)
        
        with open(RESULTS_FILE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            if not file_exists:
                writer.writerow([
                    'Date', 'Time', 'Patient Name', 'Cleared', 
                    'Health Score', 'Risk Factors', 'Confidence'
                ] + list(medical_data.keys()))
            
            row = [
                datetime.now().strftime('%Y-%m-%d'),
                datetime.now().strftime('%H:%M:%S'),
                patient_name,
                'Yes' if result['cleared'] else 'No',
                f"{result['health_score']:.1f}%",
                len(result['risks']),
                f"{result['confidence']*100:.1f}%"
            ] + [medical_data[feature] for feature in medical_data.keys()]
            
            writer.writerow(row)
    except Exception as e:
        print(f"Could not save results: {e}")

def save_patient_history(patient_name: str, medical_data: dict, result: dict):
    """Save patient history to JSON"""
    try:
        history = {}
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history = json.load(f)
        
        if patient_name not in history:
            history[patient_name] = []
        
        history[patient_name].append({
            'date': datetime.now().isoformat(),
            'data': medical_data,
            'result': {
                'cleared': result['cleared'],
                'health_score': result['health_score'],
                'risk_level': result['risk_level']
            }
        })
        
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, default=str)
    except Exception as e:
        print(f"Could not save history: {e}")

def get_statistics() -> dict:
    """Get screening statistics"""
    stats = {
        'total_screenings': 0,
        'cleared_count': 0,
        'not_cleared_count': 0,
        'clearance_rate': 0,
        'average_health_score': None,
        'risk_factor_distribution': {}
    }
    
    if os.path.exists(RESULTS_FILE):
        try:
            df = pd.read_csv(RESULTS_FILE)
            
            stats['total_screenings'] = len(df)
            stats['cleared_count'] = len(df[df['Cleared'] == 'Yes'])
            stats['not_cleared_count'] = len(df[df['Cleared'] == 'No'])
            
            if stats['total_screenings'] > 0:
                stats['clearance_rate'] = stats['cleared_count'] / stats['total_screenings'] * 100
            
            if 'Health Score' in df.columns:
                scores = df['Health Score'].str.rstrip('%').astype(float)
                stats['average_health_score'] = float(scores.mean())
            
            # Risk factor distribution
            if 'Risk Factors' in df.columns:
                risk_counts = df['Risk Factors'].value_counts().to_dict()
                stats['risk_factor_distribution'] = {str(k): int(v) for k, v in risk_counts.items()}
            
        except Exception as e:
            print(f"Could not load statistics: {e}")
    
    return stats

# API Endpoints

@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with API information"""
    return """
    <html>
        <head>
            <title>Pre-Flight Medical Screening API</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }
                h1 { color: #2c3e50; }
                .container { max-width: 800px; margin: 0 auto; }
                .endpoint { background: #f4f4f4; padding: 10px; margin: 10px 0; border-radius: 5px; }
                code { background: #e8e8e8; padding: 2px 5px; border-radius: 3px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🚀 Pre-Flight Medical Screening API</h1>
                <p>AI-Powered Health Assessment for Astronaut Candidates</p>
                
                <h2>Available Endpoints:</h2>
                
                <div class="endpoint">
                    <strong>GET /</strong> - This information page
                </div>
                
                <div class="endpoint">
                    <strong>POST /screen</strong> - Submit patient data for screening
                </div>
                
                <div class="endpoint">
                    <strong>GET /statistics</strong> - View screening statistics
                </div>
                
                <div class="endpoint">
                    <strong>GET /model/performance</strong> - Get model performance metrics
                </div>
                
                <div class="endpoint">
                    <strong>GET /model/feature-importance</strong> - View feature importance
                </div>
                
                <div class="endpoint">
                    <strong>GET /samples</strong> - View sample patient cases
                </div>
                
                <div class="endpoint">
                    <strong>GET /history/{patient_name}</strong> - Get patient screening history
                </div>
                
                <div class="endpoint">
                    <strong>GET /health</strong> - Health check
                </div>
                
                <p>Visit <a href="/docs">/docs</a> for interactive API documentation.</p>
            </div>
        </body>
    </html>
    """

@app.post("/screen", response_model=ScreeningResponse)
async def screen_patient(patient_info: PatientInfo, background_tasks: BackgroundTasks):
    """
    Submit patient medical data for AI-powered screening
    
    - **name**: Patient's full name
    - **medical_data**: All medical parameters as defined in the schema
    """
    # Convert to dict
    medical_dict = patient_info.medical_data.dict()
    
    # Assess patient
    result = engine.assess_patient(medical_dict)
    
    # Save results in background
    background_tasks.add_task(save_screening_result, patient_info.name, medical_dict, result)
    background_tasks.add_task(save_patient_history, patient_info.name, medical_dict, result)
    
    # Prepare response
    response = ScreeningResponse(
        patient_name=patient_info.name,
        cleared=result['cleared'],
        confidence=result['confidence'],
        clearance_probability=result['clearance_probability'],
        health_score=result['health_score'],
        risk_level=result['risk_level'],
        critical_issues=result['critical_issues'],
        moderate_issues=result['moderate_issues'],
        parameter_details=result['parameter_details'],
        risks=result['risks'],
        recommendations=result['recommendations'],
        timestamp=datetime.now()
    )
    
    return response

@app.get("/statistics", response_model=StatisticsResponse)
async def get_screening_statistics():
    """Get aggregate statistics from all screenings"""
    return get_statistics()

@app.get("/model/performance", response_model=ModelPerformance)
async def get_model_performance():
    """Get detailed model performance metrics"""
    performance = engine.get_model_performance()
    return ModelPerformance(
        training_accuracy=performance['training_accuracy'],
        cv_score_mean=performance['cv_score_mean'],
        cv_score_std=performance['cv_score_std'],
        feature_importance=[
            FeatureImportance(**fi) for fi in performance['feature_importance']
        ],
        model_params=performance['model_params']
    )

@app.get("/model/feature-importance")
async def get_feature_importance():
    """Get feature importance analysis"""
    importance = engine.get_feature_importance()
    
    # Sort by importance
    importance.sort(key=lambda x: x['importance'], reverse=True)
    
    return {
        "feature_importance": importance,
        "total_features": len(importance)
    }

@app.get("/samples")
async def get_sample_cases():
    """Get sample patient cases for testing"""
    sample_cases = {
        "Elite Astronaut": {
            "description": "Peak physical condition, excellent for long-duration missions",
            "medical_data": {
                'resting_heart_rate': 62,
                'blood_pressure_sys': 115,
                'blood_pressure_dia': 75,
                'vo2_max': 58,
                'body_fat_percent': 12,
                'bone_density': 1.4,
                'hemoglobin': 15.2,
                'vitamin_d': 42,
                'cholesterol': 165,
                'fasting_glucose': 85,
                'ecg_normal': 1
            }
        },
        "Moderate Candidate": {
            "description": "Meets minimum requirements, some areas need monitoring",
            "medical_data": {
                'resting_heart_rate': 78,
                'blood_pressure_sys': 128,
                'blood_pressure_dia': 82,
                'vo2_max': 42,
                'body_fat_percent': 18,
                'bone_density': 1.1,
                'hemoglobin': 13.8,
                'vitamin_d': 25,
                'cholesterol': 195,
                'fasting_glucose': 95,
                'ecg_normal': 1
            }
        },
        "At-Risk Candidate": {
            "description": "Multiple risk factors, requires medical intervention",
            "medical_data": {
                'resting_heart_rate': 88,
                'blood_pressure_sys': 142,
                'blood_pressure_dia': 92,
                'vo2_max': 32,
                'body_fat_percent': 28,
                'bone_density': 0.92,
                'hemoglobin': 11.5,
                'vitamin_d': 15,
                'cholesterol': 235,
                'fasting_glucose': 118,
                'ecg_normal': 1
            }
        },
        "Critical Case": {
            "description": "Critical health issues, immediate medical attention required",
            "medical_data": {
                'resting_heart_rate': 95,
                'blood_pressure_sys': 165,
                'blood_pressure_dia': 105,
                'vo2_max': 28,
                'body_fat_percent': 32,
                'bone_density': 0.85,
                'hemoglobin': 10.2,
                'vitamin_d': 8,
                'cholesterol': 265,
                'fasting_glucose': 135,
                'ecg_normal': 0
            }
        }
    }
    
    # Add screening results to each sample
    for name, case in sample_cases.items():
        result = engine.assess_patient(case['medical_data'])
        case['screening_result'] = {
            'cleared': result['cleared'],
            'health_score': result['health_score'],
            'risk_level': result['risk_level'],
            'critical_issues': result['critical_issues'],
            'moderate_issues': result['moderate_issues']
        }
    
    return sample_cases

@app.get("/history/{patient_name}")
async def get_patient_history(patient_name: str):
    """Get screening history for a specific patient"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                history = json.load(f)
            
            if patient_name in history:
                return {
                    "patient_name": patient_name,
                    "screenings": history[patient_name],
                    "total_screenings": len(history[patient_name])
                }
            else:
                raise HTTPException(status_code=404, detail="Patient not found")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error reading history: {str(e)}")
    else:
        raise HTTPException(status_code=404, detail="No history found")

@app.get("/normal-ranges")
async def get_normal_ranges():
    """Get normal ranges for all medical parameters"""
    return engine.normal_ranges

@app.post("/batch-screen")
async def batch_screen(patients: List[PatientInfo], background_tasks: BackgroundTasks):
    """
    Screen multiple patients in batch mode
    """
    results = []
    
    for patient in patients:
        medical_dict = patient.medical_data.dict()
        result = engine.assess_patient(medical_dict)
        
        # Save in background
        background_tasks.add_task(save_screening_result, patient.name, medical_dict, result)
        background_tasks.add_task(save_patient_history, patient.name, medical_dict, result)
        
        results.append({
            "patient_name": patient.name,
            "cleared": result['cleared'],
            "health_score": result['health_score'],
            "risk_level": result['risk_level']
        })
    
    return {
        "batch_size": len(patients),
        "results": results,
        "timestamp": datetime.now()
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": engine.model is not None,
        "training_accuracy": engine.training_accuracy,
        "timestamp": datetime.now()
    }

# For running directly with python
if __name__ == "__main__":
    import uvicorn
    print("Starting server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)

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