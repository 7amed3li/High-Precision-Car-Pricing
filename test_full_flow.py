import sys
import os
import pandas as pd
import numpy as np

# Force single core to match main.py fix
os.environ['LOKY_MAX_CPU_COUNT'] = '1'

# Add current dir to path
sys.path.append(os.getcwd())

from logic.data_manager import DataManager
from logic.model_trainer import ModelTrainer

def run_test():
    print("="*50)
    print("STARTING FULL SYSTEM VERIFICATION")
    print("="*50)

    # 1. Initialize Components
    print("\n[1] Initializing Core Components...")
    try:
        dm = DataManager()
        trainer = ModelTrainer(dm)
        print(">> Components Initialized: OK")
    except Exception as e:
        print(f">> Components Initialization FAILED: {e}")
        return

    # 2. Data Loading
    print("\n[2] Loading Data...")
    csv_path = "carPrice (1).csv"
    if not os.path.exists(csv_path):
        print(f">> Error: {csv_path} not found. Cannot proceed.")
        return
    
    success, msg = dm.load_data(csv_path)
    if success:
        print(f">> Data Loaded: OK ({len(dm.df)} rows)")
    else:
        print(f">> Data Loading FAILED: {msg}")
        return

    # 3. Preprocessing (Brand Magic + Scaling)
    print("\n[3] Preprocessing Data...")
    success, msg = dm.preprocess_data()
    if success:
        print(f">> Preprocessing: OK")
        print(f"   - Training Shape: {dm.X_train.shape}")
        print(f"   - Testing Shape: {dm.X_test.shape}")
        # Verify Brand Magic
        if 'brand' in dm.df.columns or any(c.startswith('brand_') for c in dm.X_train.columns):
             print("   - Brand Extraction: Likely OK")
        else:
             print("   - Brand Extraction: WARNING (Brand column likely encoded or missing)")
    else:
        print(f">> Preprocessing FAILED: {msg}")
        return

    # 4. Testing Algorithms
    algos = ["Linear Regression", "Random Forest", "Extra Trees", "KNN (Nearest Neighbors)", "Gradient Boosting", "XGBoost", "CatBoost", "LightGBM", "Stacking Ensemble"]
    
    for algo in algos:
        print(f"\n[4.X] Testing Algorithm: {algo}")
        
        # Test Normal Training
        trainer.use_log_target = False
        print(f"   - Training (Normal)...")
        success, msg = trainer.train_model(algo, params=None, auto_optimize=False)
        if success:
            r2 = trainer.metrics.get('R2 Score (Test)', 'N/A')
            mae = trainer.metrics.get('MAE', 'N/A')
            cv_mean = trainer.metrics.get('CV Score (Mean)', 'N/A')
            cv_std = trainer.metrics.get('CV Score (Std)', 'N/A')
            print(f"     >> SUCCESS. Test R2: {r2} | CV Mean: {cv_mean} (+/- {cv_std}) | MAE: ${mae}")
            # Verify Feature Importance
            if trainer.feature_importance:
                top = trainer.feature_importance[0]
                print(f"     >> Feature Importance OK. Top: {top}")
            elif algo != "Stacking Ensemble": # Stacking often has no importance
                print(f"     >> WARNING: No Feature Importance found.")
        else:
            print(f"     >> FAILED: {msg}")

        # Test Log Target Training (Skip Stacking for simplicity or test if desired)
        if algo != "Stacking Ensemble":
            trainer.use_log_target = True
            print(f"   - Training (Log-Target)...")
            success, msg = trainer.train_model(algo, params=None, auto_optimize=False)
            if success:
                r2 = trainer.metrics.get('R2 Score (Test)', 'N/A')
                mae = trainer.metrics.get('MAE', 'N/A')
                cv_mean = trainer.metrics.get('CV Score (Mean)', 'N/A')
                cv_std = trainer.metrics.get('CV Score (Std)', 'N/A')
                print(f"     >> SUCCESS. Test R2: {r2} | CV Mean: {cv_mean} (+/- {cv_std}) (Log Enable) | MAE: ${mae}")
            else:
                print(f"     >> FAILED (Log): {msg}")

    # 5. Test Auto-Optimization (Run on fast model like XGBoost)
    print("\n[5] Testing Auto-Optimization (XGBoost)...")
    trainer.use_log_target = False
    success, msg = trainer.train_model("XGBoost", params=None, auto_optimize=True)
    if success:
        print(f">> Auto-Optimize SUCCESS.")
        print(f"   - Best Params: {trainer.best_params}")
        print(f"   - R2 Score: {trainer.metrics.get('R2 Score (Test)', 'N/A')}")
    else:
        print(f">> Auto-Optimize FAILED: {msg}")

    # 6. Test Prediction
    print("\n[6] Testing Single Prediction...")
    # Create fake input from first row of original DF
    try:
        sample_input = {
            'horsepower': 100,
            'enginesize': 120,
            'curbweight': 2500,
            'carwidth': 65,
            'carlength': 170,
            # Add dummy values for key features
        }
        pred = trainer.predict_price(sample_input)
        if pred is not None and pred > 0:
             print(f">> Prediction SUCCESS: ${pred:,.2f}")
        else:
             print(f">> Prediction FAILED (Result invalid): {pred}")
    except Exception as e:
        print(f">> Prediction CRASHED: {e}")

    print("\n" + "="*50)
    print("VERIFICATION COMPLETE")
    print("="*50)

if __name__ == "__main__":
    run_test()
