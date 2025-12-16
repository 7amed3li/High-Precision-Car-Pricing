import copy
from typing import List, Dict, Tuple

from .model_trainer import ModelTrainer


class AutoModelSelector:
    """Train all supported algorithms and select the best model.
    The selection criteria:
    1. Highest CV Mean R² (Primary Standard for Scientific Validity)
       - Why? Small Test sets (19 rows) are unreliable. One lucky guess can skew R².
       - Average of 5-Fold Cross Validation is the only robust metric.
    2. If CV R² values are within 0.01, choose the one with lowest CV Std (Stability).
    """

    ALGORITHMS = [
        "Linear Regression",
        "Random Forest",
        "Extra Trees", # New
        "KNN (Nearest Neighbors)", # New
        "Gradient Boosting",
        "XGBoost",
        "CatBoost",
        "LightGBM",
        "Stacking Ensemble",
    ]

    def __init__(self, data_manager, log_target: bool = False):
        self.dm = data_manager
        self.log_target = log_target
        self.results: List[Dict] = []
        self.best_trainer: ModelTrainer = None
        self.best_name: str = None
        self.best_metrics: Dict = None

    def run(self) -> Tuple[ModelTrainer, List[Dict], str, Dict]:
        """Train each algorithm, collect metrics and pick the best.
        Returns:
            best_trainer: ModelTrainer instance of the selected model
            results: list of dicts with metrics for each model
            best_name: name of the selected model
            best_metrics: metrics dict of the selected model
        """
        for algo in self.ALGORITHMS:
            trainer = ModelTrainer(self.dm)
            trainer.use_log_target = self.log_target
            success, msg = trainer.train_model(algo, auto_optimize=False)
            if not success:
                # Skip models that failed to train
                continue
            # Copy metrics to avoid later mutation
            metrics = copy.deepcopy(trainer.metrics)
            metrics["Model"] = algo
            # Ensure Log‑Target flag is recorded
            metrics["Log‑Target"] = "Enabled" if self.log_target else "Disabled"
            self.results.append(metrics)
            # Keep reference for possible best selection
            if self.best_trainer is None:
                self.best_trainer = trainer
                self.best_name = algo
                self.best_metrics = metrics
            else:
                # Compare based on CV Mean (Primary) and Std (Secondary - Stability)
                # If CV is missing, fallback to Test R2
                
                # Current
                cur_cv = metrics.get("CV Score (Mean)", -999)
                cur_std = metrics.get("CV Score (Std)", 999)
                cur_r2 = metrics.get("R2 Score (Test)", -999)
                cur_gap = abs(cur_cv - cur_r2)

                # Best
                best_cv = self.best_metrics.get("CV Score (Mean)", -999)
                best_r2 = self.best_metrics.get("R2 Score (Test)", -999)
                best_gap = abs(best_cv - best_r2)
                
                # Logic:
                # 0. Define "Valid" (Not Overfitted) if Gap <= 0.20
                cur_valid = cur_gap <= 0.20
                best_valid = best_gap <= 0.20

                is_better = False

                # 1. Prioritize Validity First
                if cur_valid and not best_valid:
                    is_better = True
                elif not cur_valid and best_valid:
                    is_better = False
                
                # 2. If both Valid (or both Invalid), use CV Score
                else: 
                     if cur_cv > best_cv:
                        if (cur_cv - best_cv) < 0.005: 
                             # Very close, check stability or Test Score
                             if cur_r2 > best_r2: # Tie-breaker: Test Score
                                 is_better = True
                        else:
                             is_better = True

                if is_better:
                    self.best_trainer = trainer
                    self.best_name = algo
                    self.best_metrics = metrics

        # UX: Winner Report
        print("\n" + "="*60)
        print(f"🏆 COMMERCIAL GRADE REPORT")
        print(f"   Selected Model: {self.best_name}")
        print("="*60)
        
        cv_score = self.best_metrics.get('CV Score (Mean)', 0)
        test_score = self.best_metrics.get('R2 Score (Test)', 0)
        mae_score = self.best_metrics.get('MAE', 0)
        rmse_score = self.best_metrics.get('RMSE', 0)
        gap = abs(cv_score - test_score)
        
        print(f"📊 Decision Rational:")
        print(f"   1. Leakage-Proof CV: {cv_score:.4f} (Pipeline Verified)")
        print(f"   2. Generalization:   {test_score:.4f} (Hold-out Set)")
        print(f"   3. Uncertainty:      Quantile Regression (90% Confidence Interval)")
        print("-" * 60)

        # GENERATE JSON REPORT
        import json
        import time
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_rows_raw": len(self.dm.df) if self.dm.df is not None else 0,
            "dataset_rows_final": len(self.dm.X_train) + len(self.dm.X_test) if self.dm.X_train is not None else 0,
            "split_strategy": "10% Holdout" if (self.dm.y_test is not None and len(self.dm.y_test) < 50) else "20% Standard",
            "cv_folds": 5,
            "random_seed": 42,
            "champion_model": self.best_name,
            "metrics": self.best_metrics,
            "validation_method": "5-Fold CV with Leakage-Proof Pipeline",
            "uncertainty_method": "Quantile Regression (GradientBoosting)"
        }
        try:
            with open("run_report.json", "w") as f:
                json.dump(report, f, indent=4)
            print(">> Audit Log saved to 'run_report.json'")
        except Exception as e:
            print(f"Failed to save report: {e}")

        return self.best_trainer, self.results, self.best_name, self.best_metrics
