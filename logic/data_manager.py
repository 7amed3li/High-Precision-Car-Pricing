import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

class DataManager:
    def __init__(self):
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_columns = []
        self.encoders = {}
        # TR: StandardScaler kullanıyoruz artık (Outlier'ları zaten attık)
        # Standard Scaler genellikle Ridge/Linear modellerle daha iyi sonuç verir.
        self.scaler = StandardScaler()
        self.brand_efficiency_map = {} # Store brand mapping for prediction
        self.categorical_cols = []

    def load_data(self, file_path):
        """ Veriyi CSV dosyasından yükler."""
        try:
            self.df = pd.read_csv(file_path)
            return True, "Data loaded successfully."
        except Exception as e:
            return False, str(e)

    def preprocess_data(self):
        """TR: Veriyi işler: temizleme, feature engineering, encoding ve bölme."""
        if self.df is None:
            return False, "No data loaded."

        data = self.df.copy()

        # 1. Clean & Basic Prep
        data = self._clean_data(data)

        # 2. Outlier Removal (Aggressive - Kaggle Style)
        data = self._remove_outliers(data)
        
        # 3. Advanced Feature Engineering
        data = self._engineer_features(data)

        # 3.5 Log-Transform Skewed Features (New Optimization)
        # TR: Çarpık özellikleri (hp, enginesize) logaritmik hale getir.
        # This helps Linear Regression significantly.
        skewed_features = ['horsepower', 'enginesize', 'curbweight', 'pwr_weight_ratio']
        for col in skewed_features:
            if col in data.columns:
                # log1p is safe for 0 values
                data[col] = np.log1p(data[col])

        # 4. Categorical Encoding
        # MOVED Target Encoding to after split to prevent leakage.
        # We keep One-Hot for other columns.
        categorical_cols = data.select_dtypes(include=['object']).columns
        # Don't One-Hot CarName, we need it for Target Encoding later
        if 'CarName' in categorical_cols:
            categorical_cols = categorical_cols.drop('CarName')
            
        data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

        # 5. Define Target and Features
        if 'price' not in data.columns:
            return False, "Target column 'price' not found."

        X = data.drop('price', axis=1)
        y = data['price']
        
        self.feature_columns = X.columns.tolist()

        
        # DYNAMIC SPLIT STRATEGY (Scientific Approach)
        # 1. Small Data (< 500 rows): CV is King.
        #    Use small Test set (10%) just for sanity check. 
        #    Maximize Training Data (90%) for the CV to be robust.
        # 2. Large Data (>= 500 rows):
        #    Use standard 20% Test set for reliable generalization metrics.
        
        row_count = len(X)
        print("-" * 60)
        print(f"📊 DATASET ANALYSIS")
        print(f"   - Original Size: {row_count} rows")
        
        if row_count < 500:
            test_size = 0.10
            strategy_msg = "Small Data Strategy (< 500 rows)"
            reason_msg = "We are using a smaller Test Set (10%) to preserve more data for Training.\n     We will rely on Cross-Validation (CV) for the final verdict."
        else:
            test_size = 0.20
            strategy_msg = "Standard Strategy (>= 500 rows)"
            reason_msg = "We are using a Standard Test Set (20%) for reliable evaluation."

        print(f"   - Strategy: {strategy_msg}")
        print(f"   - Split: Train {int((1-test_size)*100)}% / Test {int(test_size*100)}%")
        print(f"   - Reason: {reason_msg}")
        print("-" * 60)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42 
        )
        
        # --- HONEST TARGET ENCODING (No Cheating) ---
        # 1. Learn strict average from Training Data Only
        if 'CarName' in self.X_train.columns:
            # Calculate mean on Train
            # We must rejoin y_train temporarily to calculate means
            train_joined = self.X_train.copy()
            train_joined['price_target'] = self.y_train
            
            self.brand_efficiency_map = train_joined.groupby('CarName')['price_target'].mean().to_dict()
            global_mean_price = self.y_train.mean()
            
            # 2. Apply to Train
            self.X_train['CarName_Encoded'] = self.X_train['CarName'].map(self.brand_efficiency_map)
            self.X_train['CarName_Encoded'] = self.X_train['CarName_Encoded'].fillna(global_mean_price)
            self.X_train.drop('CarName', axis=1, inplace=True)
            
            # 3. Apply to Test (using Train's map)
            # If a car in Test was never seen in Train, use Global Mean
            self.X_test['CarName_Encoded'] = self.X_test['CarName'].map(self.brand_efficiency_map)
            self.X_test['CarName_Encoded'] = self.X_test['CarName_Encoded'].fillna(global_mean_price)
            self.X_test.drop('CarName', axis=1, inplace=True)
            

            
        # COMMERCIAL SCHEMA PLACEHOLDERS
        # Future-proofing for VIN, Condition, Location
        if 'VIN' not in self.X_train.columns:
             # In a real DB, we would decode this.
             pass 
        if 'condition_grade' not in self.X_train.columns:
             # Assume 'Good' (3/5) if missing
             pass

        # LEAKAGE PREVENTION:
        # We NO LONGER scale here. Scaling is now done inside the Model Pipeline (ModelTrainer).
        # This prevents "Training Set Statistics" from leaking into Cross-Validation folds.
        # self.X_train = pd.DataFrame(self.scaler.fit_transform(self.X_train), ...) -> MOVED
        
        # Ensure indices are reset for clean pipelines
        self.X_train = self.X_train.reset_index(drop=True)
        self.y_train = self.y_train.reset_index(drop=True)
        self.X_test = self.X_test.reset_index(drop=True)
        self.y_test = self.y_test.reset_index(drop=True)

        # KEY FIX: Update feature_columns to match the final Transformed Data
        self.feature_columns = self.X_train.columns.tolist()

        return True, "Processed: One-Hot Encoded + Log Features + Ready for Pipeline."

    def _clean_data(self, data):
        # Handling Word-Numbers
        word_to_num = {
            'two': 2, 'three': 3, 'four': 4, 'five': 5, 
            'six': 6, 'eight': 8, 'twelve': 12
        }
        for col in ['doornumber', 'cylindernumber']:
            if col in data.columns:
                data[col] = data[col].map(word_to_num)

        # Brand Extraction & Correction
        if 'CarName' in data.columns:
            data['brand'] = data['CarName'].apply(lambda x: x.split(' ')[0])
            corrections = {
                'maxda': 'mazda', 'porcshce': 'porsche', 'toyouta': 'toyota',
                'vokswagen': 'volkswagen', 'vw': 'volkswagen'
            }
            data['brand'] = data['brand'].replace(corrections)
            # TR: CarName'i silmiyoruz! (We keep CarName for better accuracy)
            # data.drop('CarName', axis=1, inplace=True)
            
        if 'car_ID' in data.columns:
            data.drop('car_ID', axis=1, inplace=True)
            
        return data

    def _remove_outliers(self, data):
        """TR: IQR Yöntemi ile aşırı uç değerleri (fiyatı çok yüksek arabaları) atar."""
        if 'price' not in data.columns: return data
        
        Q1 = data['price'].quantile(0.25)
        Q3 = data['price'].quantile(0.75)
        IQR = Q3 - Q1
        upper_bound = Q3 + 1.5 * IQR
        
        initial_len = len(data)
        data = data[data['price'] <= upper_bound]
        
        print(f"Outlier Removal: Dropped {initial_len - len(data)} rows.")
        return data

    def _engineer_features(self, data):
        """TR: Yeni 'Akıllı özellikler' ekle."""
        if 'horsepower' in data.columns and 'curbweight' in data.columns:
            data['pwr_weight_ratio'] = data['horsepower'] / data['curbweight']
        if 'horsepower' in data.columns and 'enginesize' in data.columns:
            data['engine_efficiency'] = data['horsepower'] / data['enginesize']
        if 'highwaympg' in data.columns and 'citympg' in data.columns:
            data['avg_mpg'] = (data['highwaympg'] + data['citympg']) / 2
        
        # Luxury Flag
        luxury_brands = ['buick', 'jaguar', 'porsche', 'bmw', 'volvo', 'audi']
        if 'brand' in data.columns:
             data['is_luxury'] = data['brand'].apply(lambda x: 1 if x in luxury_brands else 0)
        return data

    # Helper for simple brand extraction if needed, but One-Hot handles it.
    def get_data_preview(self):
        if self.df is not None:
            return self.df
        return None
