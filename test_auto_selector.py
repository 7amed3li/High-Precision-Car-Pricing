import sys
from PyQt5.QtWidgets import QApplication
from logic.data_manager import DataManager
from logic.auto_model_selector import AutoModelSelector

def test_auto_selector():
    print("Initializing DataManager...")
    dm = DataManager()
    # Load sample data (using the user's file if known location, else create dummy)
    # Using the path from user_info: 'c:/Users/Hp/OneDrive/Desktop/Optimizasyon/carPrice (1).csv'
    # Or 'carPrice.csv' if that was the original name. The summary says 'carPrice (1).csv'.
    # Let's try to load 'carPrice (1).csv'.
    fpath = 'carPrice (1).csv'
    import os
    if not os.path.exists(fpath):
        fpath = 'carPrice.csv' # Fallback
    
    if os.path.exists(fpath):
        print(f"Loading data from {fpath}...")
        dm.load_data(fpath)
        dm.preprocess_data()
        
        print("\nRunning AutoModelSelector...")
        # Only test a subset if possible, but we can't easily limit algorithms in the class without modifying it.
        # However, for a test we can mock ModelTrainer or just let it run (might take a minute).
        # To be safe and quick, since we just want to see if it crashes:
        selector = AutoModelSelector(dm)
        # Mocking ALGORITHMS to run only 2 fast ones for test
        selector.ALGORITHMS = ['Linear Regression', 'Decision Tree'] # Decision Tree not in list?
        # Check available algorithms in ModelTrainer or selector
        # 'Linear Regression' and 'Random Forest' are definitely there.
        selector.ALGORITHMS = ['Linear Regression']
        
        best_model, results, best_name, metrics = selector.run()
        
        print("\nResults:")
        for res in results:
            print(res)
            
        print(f"\nBest Model: {best_name}")
        print(f"Best Metrics: {metrics}")
        
        if best_model is not None:
            print("SUCCESS: AutoModelSelector returned a model.")
        else:
            print("FAILURE: AutoModelSelector did not return a model.")
            
    else:
        print("Test Skipped: CSV file not found for testing.")

if __name__ == "__main__":
    test_auto_selector()
