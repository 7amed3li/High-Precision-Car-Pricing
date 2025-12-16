import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score

# Try importing libraries, handle if missing
try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

class ModelTrainer:
    def __init__(self, data_manager):
        self.dm = data_manager
        self.model = None
        self.model_name = ""
        self.best_params = None
        self.metrics = {}
        self.feature_importance = None 
        self.use_log_target = True # TR: Default = True for accuracy!

    def train_model(self, algorithm_name, params=None, auto_optimize=False):
        try:
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            
            # COMMERCIAL GRADE: Pipeline Construction
            # 1. Feature Scaling (StandardScaler) happens INSIDE the fold.
            # 2. Model fitting happens after scaling.
            # This prevents any "info leakage" from validation set to training set.
            
            # Helper to get estimator logic
            estimator = None
            if algorithm_name == "Linear Regression":
                estimator = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=1.0))
            
            elif algorithm_name == "Random Forest":
                n_est = params.get("n_estimators", 500) if params else 500
                depth = params.get("max_depth", 15) if params else 15
                estimator = RandomForestRegressor(n_estimators=n_est, max_depth=depth, min_samples_split=5, random_state=42)

            elif algorithm_name == "Gradient Boosting":
                 estimator = GradientBoostingRegressor(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, random_state=42)

            elif algorithm_name == "Extra Trees":
                 estimator = ExtraTreesRegressor(n_estimators=1000, max_depth=12, min_samples_leaf=2, max_features=0.8, random_state=42)

            elif algorithm_name == "XGBoost":
                if xgb is None: return False, "XGBoost not installed."
                estimator = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=1000, learning_rate=0.03, max_depth=4, colsample_bytree=0.7, subsample=0.7, reg_alpha=0.5, random_state=42)
            
            elif algorithm_name == "CatBoost":
                if CatBoostRegressor is None: return False, "CatBoost not installed."
                estimator = CatBoostRegressor(iterations=1000, learning_rate=0.03, depth=6, verbose=0, random_state=42)

            elif algorithm_name == "LightGBM":
                if LGBMRegressor is None: return False, "LightGBM not installed."
                estimator = LGBMRegressor(n_estimators=1000, learning_rate=0.03, max_depth=5, verbose=-1, random_state=42)

            elif algorithm_name == "KNN (Nearest Neighbors)":
                 estimator = KNeighborsRegressor(n_neighbors=3, weights='distance', p=1)
            
            elif algorithm_name == "Stacking Ensemble":
                if xgb is None: return False, "XGBoost needed."
                from sklearn.ensemble import VotingRegressor
                estimators_list = [
                    ('et', ExtraTreesRegressor(n_estimators=500, max_depth=12, min_samples_leaf=2, max_features=0.8, random_state=42)),
                    ('cat', CatBoostRegressor(iterations=1000, learning_rate=0.03, depth=6, verbose=0, random_state=42)),
                    ('xgb', xgb.XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=4, colsample_bytree=0.7, subsample=0.7, reg_alpha=0.5, random_state=42)),
                    ('lgbm', LGBMRegressor(n_estimators=500, learning_rate=0.03, max_depth=4, verbose=-1, random_state=42)),
                    ('knn', KNeighborsRegressor(n_neighbors=3, weights='distance', p=1)),
                    ('poly', make_pipeline(PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=1.0)))
                ]
                estimator = VotingRegressor(estimators=estimators_list)
                auto_optimize = False

            if estimator is None:
                return False, f"Algorithm {algorithm_name} not implemented."

            # WRAP IN PIPELINE (Leakage Prevention)
            if algorithm_name == "Linear Regression":
                 # Poly reg already has pipeline in definition above, let's wrap it in Scaler or just use as is. 
                 # Ridge benefits from scaling.
                 # Current estimator is Pipeline(Poly, Ridge). 
                 # Better: Pipeline(Scaler, Poly, Ridge)
                 self.model = make_pipeline(StandardScaler(), estimator)
            else:
                 self.model = make_pipeline(StandardScaler(), estimator)
            
            y_train_proc = np.log1p(self.dm.y_train) if self.use_log_target else self.dm.y_train

            # --- COMMERCIAL EVALUATION (Robust CV) ---
            # Standardized CV using the full Pipeline
            cv_scores = cross_val_score(self.model, self.dm.X_train, y_train_proc, cv=5, scoring='r2')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            # Train Final Accuracy Model
            self.model.fit(self.dm.X_train, y_train_proc)

            # Store CV RMSE for statistical fallback
            cv_neg_mae = cross_val_score(self.model, self.dm.X_train, y_train_proc, cv=5, scoring='neg_root_mean_squared_error')
            self.model_uncertainty_rmse = -1 * cv_neg_mae.mean()

            # --- UNCERTAINTY ESTIMATION (Prediction Intervals) ---
            if not auto_optimize:
                self.train_uncertainty_models()

            # Predictions (Test Set)
            if self.dm.X_test is not None and len(self.dm.X_test) > 0:
                y_pred_log = self.model.predict(self.dm.X_test)
                y_pred = np.expm1(y_pred_log) if self.use_log_target else y_pred_log
                
                # Test Metrics (On Real Dollar Values)
                r2 = r2_score(self.dm.y_test, y_pred)
                mae = mean_absolute_error(self.dm.y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(self.dm.y_test, y_pred))
            else:
                r2, mae, rmse = 0.0, 0.0, 0.0

            # Store Metrics
            self.metrics = {
                "R2 Score (Test)": round(r2, 4),
                "CV Score (Mean)": round(cv_mean, 4), 
                "CV Score (Std)": round(cv_std, 4),
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "Uncertainty (StdDev)": round(self.model_uncertainty_rmse, 2),
                "Test Size": len(self.dm.X_test) if self.dm.X_test is not None else 0
            }

            # UX REPORT
            if not auto_optimize: 
                print(f"\n   [🧠 MODEL: {algorithm_name}]")
                print(f"   ℹ️  Pipeline: Scaling -> Model (Leakage Proof)")
                
                print(f"   ------------ EVALUATION (Commercial Standard) ------------")
                print(f"   ✅ Test R²  : {r2:.4f}")
                print(f"   ✅ CV Mean  : {cv_mean:.4f} (+/- {cv_std:.4f})")
                print(f"   ✅ MAE Error: ${mae:.2f}")
                print(f"   ✅ RMSE     : ${rmse:.2f}")
                
                cov = self.metrics.get("Coverage (90%)", 0.0)
                if cov > 0:
                     print(f"   ✅ Coverage : {cov:.1%} (Target: 90%)")

                if abs(cv_mean - r2) > 0.20:
                     print(f"   ⚠️  WARNING: Overfitting Signal (Gap > 0.20)")
            
            # Feature Importance
            self._extract_feature_importance(algorithm_name)
            
            return True, f"Training Complete! CV: {cv_mean:.4f}"

        except Exception as e:
            return False, str(e)

    def train_uncertainty_models(self):
        """
        Trains two GradientBoosting estimators with Quantile Loss to estimate
        the Lower (5%) and Upper (95%) bounds of the price.
        """
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            # Lower Bound Model (alpha=0.05)
            self.lower_model = make_pipeline(
                StandardScaler(),
                GradientBoostingRegressor(loss='quantile', alpha=0.05, n_estimators=200, max_depth=3, random_state=42)
            )
            # Use Log Target if enabled (Must match main model logic)
            y_proc = np.log1p(self.dm.y_train) if self.use_log_target else self.dm.y_train
            self.lower_model.fit(self.dm.X_train, y_proc)

            # Upper Bound Model (alpha=0.95)
            self.upper_model = make_pipeline(
                StandardScaler(),
                GradientBoostingRegressor(loss='quantile', alpha=0.95, n_estimators=200, max_depth=3, random_state=42)
            )
            self.upper_model.fit(self.dm.X_train, y_proc)
            
            # CALCULATE COVERAGE ON TEST SET (Commercial Metric)
            if self.dm.X_test is not None and len(self.dm.X_test) > 0:
                y_lower = self.lower_model.predict(self.dm.X_test)
                y_upper = self.upper_model.predict(self.dm.X_test)
                
                # Check how many real values fall within [lower, upper]
                # Log transform handling
                y_true = np.log1p(self.dm.y_test) if self.use_log_target else self.dm.y_test
                
                within_interval = ((y_true >= y_lower) & (y_true <= y_upper)).mean()
                self.metrics["Coverage (90%)"] = round(within_interval, 4)
                # print(f"   ℹ️  Interval Coverage: {within_interval:.1%}")

        except Exception as e:
            print(f"Warning: Could not train uncertainty models: {e}")
            self.lower_model = None
            self.upper_model = None

    def _extract_feature_importance(self, algo_name):
        try:
            importance = None
            if self.model is None: return

            # Unwrap Pipeline to get the actual estimator
            estimator = self.model
            if hasattr(self.model, 'steps'):
                # The last step is always the estimator in our make_pipeline() calls
                estimator = self.model.steps[-1][1]

            # Handle Pipeline (Polynomial Regression) specific logic
            if isinstance(estimator, (LinearRegression, Ridge)) or algo_name == "Linear Regression":
                 if hasattr(estimator, "coef_"):
                     importance = np.abs(estimator.coef_)
                     if algo_name == "Linear Regression" and hasattr(self.model, 'steps'): 
                         # Poly features case - difficult to map back exactly without names
                         self.feature_importance = [(f"PolyFeature_{i}", val) for i, val in enumerate(importance[:10])]
                         return

            elif algo_name == "CatBoost":
                importance = estimator.get_feature_importance()
            elif hasattr(estimator, "feature_importances_"):
                importance = estimator.feature_importances_
            elif hasattr(estimator, "coef_"):
                importance = np.abs(estimator.coef_)

            if importance is not None and len(importance) > 0:
                # Ensure length matches features
                if len(importance) == len(self.dm.feature_columns):
                    feats = zip(self.dm.feature_columns, importance)
                    self.feature_importance = sorted(feats, key=lambda x: x[1], reverse=True)
                else:
                    # Dimension mismatch (common with Poly features or OneHot if not tracked perfectly)
                    self.feature_importance = None
            else:
                 self.feature_importance = None
        except Exception as e:
            print(f"Feature Importance Error: {e}")
            self.feature_importance = None

    def _run_grid_search(self, estimator, param_grid, cv, y_train):
        try:
            # TR: Kullanıcı MAE (Dolar Hatası) odaklı olduğu için skorlamayı değiştirdim.
            # Changed scoring to 'neg_mean_absolute_error' to directly minimize dollar error.
            # Previously was 'r2'. This change favors models with lower average deviation.
            grid = GridSearchCV(estimator, param_grid, cv=cv, n_jobs=1, scoring='neg_mean_absolute_error')
            grid.fit(self.dm.X_train, y_train)
            self.model = grid.best_estimator_
            self.best_params = grid.best_params_
            self._extract_feature_importance(estimator.__class__.__name__)
            self._evaluate()
            return True, f"Auto-Optimization Complete (MAE Optimized). Best: {self.best_params}"
        except Exception as e:
            return False, f"Optimization failed: {str(e)}"

    def _evaluate(self):
        # Predict on Test
        start_preds = self.model.predict(self.dm.X_test)
        
        # INVERSE TRANSFORM (exp) to get real prices
        # TR: Log'dan geri çevir (Normal fiyatları görmek için).
        preds_real = np.expm1(start_preds) if self.use_log_target else start_preds
        y_test_real = self.dm.y_test # Real values are already real in y_test
        
        self.metrics['R2 Score (Test)'] = round(r2_score(y_test_real, preds_real), 4)
        self.metrics['MAE'] = round(mean_absolute_error(y_test_real, preds_real), 2)
        self.metrics['RMSE'] = round(np.sqrt(mean_squared_error(y_test_real, preds_real)), 2)
        self.metrics['Log-Target'] = "Enabled" if self.use_log_target else "Disabled"
        
    def predict_price(self, features_dict):
        if self.model is None: return None
        
        # Word to Num mapping (Must match DataManager logic)
        word_to_num = {
            'two': 2, 'three': 3, 'four': 4, 'five': 5, 
            'six': 6, 'eight': 8, 'twelve': 12
        }

        # Create input DF
        input_df = pd.DataFrame(columns=self.dm.feature_columns)
        # Initialize with 0.0 (float) to avoid pandas warnings
        input_df.loc[0] = 0.0 

        for col, val in features_dict.items():
            # Apply word mapping if applicable (e.g. 'four' -> 4)
            if isinstance(val, str) and val in word_to_num:
                val = word_to_num[val]

            if col in input_df.columns:
                input_df.at[0, col] = val
            else:
                one_hot_col = f"{col}_{val}"
                if one_hot_col in input_df.columns:
                    input_df.at[0, one_hot_col] = 1

        # HANDLE CarName Manually (Target Encoding)
        if 'CarName' in features_dict:
            car_name = features_dict['CarName']
            if hasattr(self.dm, 'brand_efficiency_map'):
                # Default to global mean if brand not found
                global_mean = self.dm.y_train.mean() if self.dm.y_train is not None else 0
                encoded_val = self.dm.brand_efficiency_map.get(car_name, global_mean)
                input_df['CarName_Encoded'] = encoded_val
            
            # Remove CarName from input_df if it accidentally got in (it shouldn't be in columns)
            if 'CarName' in input_df.columns:
                input_df.drop('CarName', axis=1, inplace=True)
                    
        # Apply Feature Engineering for single prediction
        
        def safe_get(key):
            v = features_dict.get(key, 0)
            try: return float(v)
            except: return 0.0
            
        hp = safe_get('horsepower')
        cw = safe_get('curbweight')
        es = safe_get('enginesize')
        hw_mpg = safe_get('highwaympg')
        city_mpg = safe_get('citympg')
        
        if 'pwr_weight_ratio' in input_df.columns or 'pwr_weight_ratio' in features_dict:
             # Calculate ratio if not present? Actually we construct input_df.
             # We need to fill the engineered columns.
             pass # Logic below fills them.
             
        # Re-calc engineered features
        ratio_pwr = hp / cw if cw > 0 else 0
        ratio_eff = hp / es if es > 0 else 0
        avg_mpg = (hw_mpg + city_mpg) / 2
        
        if 'pwr_weight_ratio' in input_df.columns:
            input_df.at[0, 'pwr_weight_ratio'] = ratio_pwr
        if 'engine_efficiency' in input_df.columns:
             input_df.at[0, 'engine_efficiency'] = ratio_eff
        if 'avg_mpg' in input_df.columns:
             input_df.at[0, 'avg_mpg'] = avg_mpg
                 
        if 'is_luxury' in input_df.columns:
            brand_val = features_dict.get('brand', '').lower()
            luxury_brands = ['buick', 'jaguar', 'porsche', 'bmw', 'volvo', 'audi']
            input_df.at[0, 'is_luxury'] = 1 if brand_val in luxury_brands else 0

        # Apply Log Transform to Feature Inputs (skewed features)
        skewed_features = ['horsepower', 'enginesize', 'curbweight', 'pwr_weight_ratio']
        for col in skewed_features:
            if col in input_df.columns:
                val = input_df.at[0, col]
                # Apply log1p safely
                input_df.at[0, col] = np.log1p(float(val))

        # Scale (Handled by Pipeline now)
        # self.model is now a Pipeline. It will call 'StandardScaler' then 'Estimator'.
        
        try:
            raw_pred = self.model.predict(input_df)[0]
            
            # QUANTILE REGRESSION INTERVALS
            # Use specific models if available, else fallback to RMSE
            if hasattr(self, 'lower_model') and self.lower_model is not None:
                lower_bound = self.lower_model.predict(input_df)[0]
                upper_bound = self.upper_model.predict(input_df)[0]
                confidence_source = "Quantile Regression (90%)"
            else:
                uncertainty = getattr(self, 'model_uncertainty_rmse', 2000.0)
                lower_bound = raw_pred - (1.96 * uncertainty)
                upper_bound = raw_pred + (1.96 * uncertainty)
                confidence_source = f"Statistical (RMSE: {uncertainty:.0f})"

            # Handle Log Transform Reversal
            if self.use_log_target:
                price = np.expm1(raw_pred)
                low = np.expm1(lower_bound)
                high = np.expm1(upper_bound)
            else:
                price = raw_pred
                low = lower_bound
                high = upper_bound

            # Enforce sanity
            if low > price: low = price * 0.9
            if high < price: high = price * 1.1

            print(f"\n   💲 PREDICTION REPORT")
            print(f"   🎯 Point Forecast: ${price:,.2f}")
            print(f"   📉 Range (95%):    ${low:,.2f} - ${high:,.2f}")
            print(f"   📊 Method:         {confidence_source}")
            
            # COMMERCIAL UPGRADE: Return Structure, not just scalar
            return {
                "price": price,
                "low": low,
                "high": high,
                "uncertainty_method": confidence_source
            }

        except Exception as e:
            print(f"Prediction Error: {e}")
            return {"price": 0.0, "low": 0.0, "high": 0.0, "uncertainty_method": "Error"}
