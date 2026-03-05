import requests
import json

# Base URL
base_url = "http://localhost:8000"

print("="*60)
print("TESTING PRE-FLIGHT MEDICAL SCREENING API")
print("="*60)

# Test 1: Health check
print("\n1. Testing Health Endpoint...")
try:
    response = requests.get(f"{base_url}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"   Error: {e}")

# Test 2: Get sample cases
print("\n2. Getting Sample Cases...")
try:
    response = requests.get(f"{base_url}/samples")
    print(f"   Status: {response.status_code}")
    samples = response.json()
    print(f"   Found {len(samples)} sample cases")
    for case_name in samples.keys():
        print(f"   - {case_name}")
except Exception as e:
    print(f"   Error: {e}")

# Test 3: Screen an elite astronaut
print("\n3. Screening Elite Astronaut Candidate...")
elite_data = {
    "name": "John Doe",
    "medical_data": {
        "resting_heart_rate": 62,
        "blood_pressure_sys": 115,
        "blood_pressure_dia": 75,
        "vo2_max": 58,
        "body_fat_percent": 12,
        "bone_density": 1.4,
        "hemoglobin": 15.2,
        "vitamin_d": 42,
        "cholesterol": 165,
        "fasting_glucose": 85,
        "ecg_normal": 1
    }
}

try:
    response = requests.post(f"{base_url}/screen", json=elite_data)
    print(f"   Status: {response.status_code}")
    result = response.json()
    print(f"   Cleared: {result['cleared']}")
    print(f"   Health Score: {result['health_score']:.1f}%")
    print(f"   Risk Level: {result['risk_level']}")
    print(f"   Confidence: {result['confidence']:.1%}")
except Exception as e:
    print(f"   Error: {e}")

# Test 4: Screen an at-risk candidate
print("\n4. Screening At-Risk Candidate...")
at_risk_data = {
    "name": "Jane Smith",
    "medical_data": {
        "resting_heart_rate": 88,
        "blood_pressure_sys": 142,
        "blood_pressure_dia": 92,
        "vo2_max": 32,
        "body_fat_percent": 28,
        "bone_density": 0.92,
        "hemoglobin": 11.5,
        "vitamin_d": 15,
        "cholesterol": 235,
        "fasting_glucose": 118,
        "ecg_normal": 1
    }
}

try:
    response = requests.post(f"{base_url}/screen", json=at_risk_data)
    print(f"   Status: {response.status_code}")
    result = response.json()
    print(f"   Cleared: {result['cleared']}")
    print(f"   Health Score: {result['health_score']:.1f}%")
    print(f"   Risk Level: {result['risk_level']}")
    print(f"   Critical Issues: {result['critical_issues']}")
    if result['risks']:
        print("   Risks:")
        for risk in result['risks'][:3]:
            print(f"     - {risk}")
except Exception as e:
    print(f"   Error: {e}")

# Test 5: Get feature importance
print("\n5. Getting Feature Importance...")
try:
    response = requests.get(f"{base_url}/model/feature-importance")
    print(f"   Status: {response.status_code}")
    data = response.json()
    print("   Top 5 Most Important Features:")
    for i, feat in enumerate(data['feature_importance'][:5], 1):
        print(f"     {i}. {feat['name']}: {feat['importance']:.2%}")
except Exception as e:
    print(f"   Error: {e}")

# Test 6: Get statistics
print("\n6. Getting Screening Statistics...")
try:
    response = requests.get(f"{base_url}/statistics")
    print(f"   Status: {response.status_code}")
    stats = response.json()
    print(f"   Total Screenings: {stats['total_screenings']}")
    print(f"   Clearance Rate: {stats['clearance_rate']:.1f}%")
except Exception as e:
    print(f"   Error: {e}")

print("\n" + "="*60)
print("API Testing Complete!")
print("="*60)