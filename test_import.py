# test_import.py
print("Testing imports...")

try:
    import fastapi
    print("✅ fastapi imported")
except ImportError as e:
    print(f"❌ fastapi import failed: {e}")

try:
    import pandas as pd
    print("✅ pandas imported")
except ImportError as e:
    print(f"❌ pandas import failed: {e}")

try:
    import numpy as np
    print("✅ numpy imported")
except ImportError as e:
    print(f"❌ numpy import failed: {e}")

try:
    import sklearn
    print("✅ sklearn imported")
except ImportError as e:
    print(f"❌ sklearn import failed: {e}")

print("\nTesting main module...")
try:
    import main
    print("✅ main module imported successfully")
    print(f"✅ main.app exists: {hasattr(main, 'app')}")
except Exception as e:
    print(f"❌ main import failed: {e}")
    import traceback
    traceback.print_exc()