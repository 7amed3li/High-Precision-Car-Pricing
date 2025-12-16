from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QTableWidget,
                             QTableWidgetItem, QMessageBox, QTabWidget, QGroupBox,
                             QHeaderView, QTextEdit, QComboBox, QDialog, QProgressDialog)
from PyQt5.QtWidgets import QLineEdit, QAction, QMenu

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
from logic.data_manager import DataManager
from logic.model_trainer import ModelTrainer
from logic.auto_model_selector import AutoModelSelector
from gui.settings_widget import SettingsWidget
import matplotlib.pyplot as plt
plt.style.use('dark_background') # Apply dark theme to plots
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class TrainWorker(QThread):
    # TR: Arka planda model eğitimini yürüten iş parçacığı (Thread).
    finished = pyqtSignal(bool, str)

    def __init__(self, trainer, algo, params, auto, log_target):
        super().__init__()
        self.trainer = trainer
        self.algo = algo
        self.params = params
        self.auto = auto
        self.log_target = log_target

    def run(self):
        # TR: Eğitimi başlatır.
        self.trainer.use_log_target = self.log_target
        success, msg = self.trainer.train_model(self.algo, self.params, self.auto)
        self.finished.emit(success, msg)

class AutoSelectWorker(QThread):
    finished = pyqtSignal(object, list, str, dict)
    
    def __init__(self, dm, log_target):
        super().__init__()
        self.dm = dm
        self.log_target = log_target

    def run(self):
        selector = AutoModelSelector(self.dm, log_target=self.log_target)
        best_trainer, results, best_name, best_metrics = selector.run()
        self.finished.emit(best_trainer, results, best_name, best_metrics)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # TR: Pencere başlığı ve boyutu.
        self.setWindowTitle("Car Price Optimization & Prediction")
        self.setGeometry(100, 100, 1000, 700)

        # Logic Modules
        self.dm = DataManager()
        self.trainer = ModelTrainer(self.dm)

        # UI Setup
        self.init_ui()

    def init_ui(self):
        # TR: Arayüz elemanlarını oluştur.
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # Top Bar: Language Selection
        top_bar = QHBoxLayout()
        top_bar.addStretch()
        
        # New: Auto Select Best Model Button in Top Bar
        self.btn_auto_select = QPushButton("Auto Select Best Model")
        self.btn_auto_select.setObjectName("btnAutoSelect") # Reuse same style
        self.btn_auto_select.setCursor(Qt.PointingHandCursor)
        self.btn_auto_select.clicked.connect(self.auto_select_best_model)
        top_bar.addWidget(self.btn_auto_select)
        
        top_bar.addSpacing(20) # Space between button and lang selector
        
        top_bar.addWidget(QLabel("Language / Dil:"))
        self.combo_lang = QComboBox()
        self.combo_lang.addItems(["English", "Türkçe"])
        self.combo_lang.currentIndexChanged.connect(self.change_language)
        top_bar.addWidget(self.combo_lang)
        layout.addLayout(top_bar)

        # Tabs
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # Tab 1: Data View
        self.tab_data = QWidget()
        self.setup_data_tab()
        self.tabs.addTab(self.tab_data, "Data Manager")

        # Tab 2: Training & Optimization
        self.tab_train = QWidget()
        self.setup_train_tab()
        self.tabs.addTab(self.tab_train, "Training & Optimization")

        # Tab 3: Prediction
        self.tab_predict = QWidget()
        self.setup_predict_tab()
        self.tabs.addTab(self.tab_predict, "Price Prediction")
        
        # Initialize Texts
        self.current_lang = "en"
        self.init_translations()

    def init_translations(self):
        self.tr_map = {
            "en": {
                "title": "Car Price Optimization & Prediction",
                "tab_data": "Data Manager",
                "tab_train": "Training & Optimization",
                "tab_predict": "Price Prediction",
                "btn_load": "Load CSV Data",
                "status_ready": "Status: Ready",
                "btn_train": "Start Optimization/Training",
                "lbl_result_ph": "Metrics will appear here...",
                "btn_predict": "Predict Price",
                "result_ph": "Result: ?",
                "msg_train_success": "Training Complete!",
                "msg_train_fail": "Training Failed",
                "lbl_algo": "Select Algorithm:",
                "btn_auto_select_text": "Auto Select Best Model",
                "chk_auto": "Auto-Optimize (Best Model)",
                "lbl_log_target": "Use Log Target (Math Trick)",
                "group_params": "Manual Parameters",
                "param_n_estimators": "N Estimators (Trees):",
                "param_max_depth": "Max Depth:",
                "param_learning_rate": "Learning Rate:",
                "warn_no_model": "Please train a model first!",
                "err_error": "Error",
                "lbl_actual_price": "Actual Price",
                "lbl_pred_price": "Predicted Price",
                "plot_title": "Actual vs Predicted Prices",
                # New keys
                "lbl_cv_score": "CV Score (Mean)",
                "lbl_r2_score": "R2 Score (Test)",
                "lbl_mae": "MAE",
                "lbl_rmse": "RMSE",
                "lbl_feat_imp_title": "Top 10 Feature Importance",
                "lbl_imp_axis": "Importance",
                 # Data Column Translations (add as needed)
                "cols": {
                    "symboling": "Risk Rating (Symboling)",
                    "brand": "Car Brand",
                    "fueltype": "Fuel Type",
                    "aspiration": "Aspiration (Turbo/Std)",
                    "doornumber": "Number of Doors",
                    "carbody": "Car Body Type",
                    "drivewheel": "Drive Wheel",
                    "enginelocation": "Engine Location",
                    "wheelbase": "Wheelbase",
                    "carlength": "Car Length",
                    "carwidth": "Car Width",
                    "carheight": "Car Height",
                    "curbweight": "Curb Weight",
                    "enginetype": "Engine Type",
                    "cylindernumber": "Number of Cylinders",
                    "enginesize": "Engine Size",
                    "fuelsystem": "Fuel System",
                    "boreratio": "Bore Ratio",
                    "stroke": "Stroke",
                    "compressionratio": "Compression Ratio",
                    "horsepower": "Horsepower",
                    "peakrpm": "Peak RPM",
                    "citympg": "City MPG",
                    "highwaympg": "Highway MPG",
                    "CarName": "Car Model"
                }
            },
            "tr": {
                "title": "Araç Fiyat Optimizasyonu ve Tahmini",
                "tab_data": "Veri Yöneticisi",
                "tab_train": "Eğitim ve Optimizasyon",
                "tab_predict": "Fiyat Tahmini",
                "btn_load": "CSV Verisi Yükle",
                "status_ready": "Durum: Hazır",
                "btn_train": "Optimizasyonu/Eğitimi Başlat",
                "lbl_result_ph": "Sonuçlar burada görünecek...",
                "btn_predict": "Fiyatı Tahmin Et",
                "result_ph": "Sonuç: ?",
                "msg_train_success": "Eğitim Tamamlandı!",
                "msg_train_fail": "Eğitim Başarısız",
                "lbl_algo": "Algoritma Seç:",
                "btn_auto_select_text": "Otomatik Model Seçimi (En İyi)",
                "chk_auto": "Otomatik Optimizasyon (En İyi Model)",
                "lbl_log_target": "Log Hedef Dönüşümü Kullan (Matematiksel Hile)",
                "group_params": "Manuel Parametreler",
                "param_n_estimators": "Ağaç Sayısı (Estimators):",
                "param_max_depth": "Maksimum Derinlik:",
                "param_learning_rate": "Öğrenme Oranı (Learning Rate):",
                "warn_no_model": "Lütfen önce bir model eğitin!",
                "err_error": "Hata",
                "lbl_actual_price": "Gerçek Fiyat",
                "lbl_pred_price": "Tahmin Edilen Fiyat",
                "plot_title": "Gerçek ve Tahmini Fiyatlar",
                # New Keys
                "lbl_cv_score": "Çapraz Doğrulama Skoru (Ort):",
                "lbl_r2_score": "R2 Skoru (Test):",
                "lbl_mae": "Ortalama Mutlak Hata (MAE):",
                "lbl_rmse": "Kök Ortalama Kare Hatası (RMSE):",
                "lbl_feat_imp_title": "En Önemli 10 Özellik",
                "lbl_imp_axis": "Önem Derecesi",
                # Column Translations
                "cols": {
                    "symboling": "Risk Derecesi (Symboling)",
                    "brand": "Araç Markası",
                    "fueltype": "Yakıt Tipi",
                    "aspiration": "Havalandırma (Aspiration)",
                    "doornumber": "Kapı Sayısı",
                    "carbody": "Kasa Tipi (Carbody)",
                    "drivewheel": "Çekiş Sistemi (Drivewheel)",
                    "enginelocation": "Motor Konumu",
                    "wheelbase": "Aks Mesafesi (Wheelbase)",
                    "carlength": "Araç Uzunluğu",
                    "carwidth": "Araç Genişliği",
                    "carheight": "Araç Yüksekliği",
                    "curbweight": "Boş Ağırlık",
                    "enginetype": "Motor Tipi",
                    "cylindernumber": "Silindir Sayısı",
                    "enginesize": "Motor Hacmi",
                    "fuelsystem": "Yakıt Sistemi",
                    "boreratio": "Piston Çapı (Bore Ratio)",
                    "stroke": "Strok",
                    "compressionratio": "Sıkıştırma Oranı",
                    "horsepower": "Beygir Gücü (HP)",
                    "peakrpm": "Maksimum Devir (RPM)",
                    "citympg": "Şehir İçi Yakıt (MPG)",
                    "highwaympg": "Şehir Dışı Yakıt (MPG)",
                    "CarName": "Araç Modeli"
                }
            }
        }

    def change_language(self):
        lang = "tr" if self.combo_lang.currentText() == "Türkçe" else "en"
        self.current_lang = lang
        t = self.tr_map[lang]
        
        # Main Window
        self.setWindowTitle(t["title"])
        self.tabs.setTabText(0, t["tab_data"])
        self.tabs.setTabText(1, t["tab_train"])
        self.tabs.setTabText(2, t["tab_predict"])
        
        # Data Tab
        self.btn_load.setText(t["btn_load"])
        # Update status text only if it's the default "Ready"
        if "Ready" in self.lbl_status.text() or "Hazır" in self.lbl_status.text():
             self.lbl_status.setText(t["status_ready"])
             
        # Train Tab
        self.btn_train.setText(t["btn_train"])
        if "Metrics" in self.lbl_result.text() or "Sonuçlar" in self.lbl_result.text():
            self.lbl_result.setText(t["lbl_result_ph"])
            
        # Predict Tab
        self.btn_predict.setText(t["btn_predict"])
        if "?" in self.lbl_prediction_result.text():
            self.lbl_prediction_result.setText(t["result_ph"])
            
        # Settings Widget
        self.settings.retranslate_ui(t)
        
        # New: Update Auto Select Button
        self.btn_auto_select.setText(t.get("btn_auto_select_text", "Auto Select Best Model"))

        
        # Redraw plot if exists to update labels
        if hasattr(self, 'figure') and self.trainer.model is not None:
             self.plot_results()
        while self.predict_form.count():
            item = self.predict_form.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.input_fields = {}

        if self.dm.df is None:
            return

        from PyQt5.QtWidgets import QLineEdit, QComboBox
        
        df = self.dm.df
        t = self.tr_map[self.current_lang]
        for col in df.columns:
            if col == 'price' or col == 'car_ID':
                continue
                
            # Translate label
            label_text = t["cols"].get(col, col) # Fallback to col name if not found
            label = QLabel(label_text)
            
            # Check if categorical in original df
            if df[col].dtype == 'object' or col == 'CarName':
                widget = QComboBox()
                unique_vals = sorted(df[col].astype(str).unique())
                widget.addItems(unique_vals)
            else:
                widget = QLineEdit()
                widget.setPlaceholderText("0")
                
            self.predict_form.addRow(label, widget)
            self.input_fields[col] = widget

    def setup_data_tab(self):
        layout = QVBoxLayout(self.tab_data)

        # Control Panel Card
        control_group = QGroupBox("Data Controls")
        control_layout = QHBoxLayout(control_group)

        self.btn_load = QPushButton("Load CSV Data")
        self.btn_load.setObjectName("btnInfo") # Reuse Info style for Load button
        self.btn_load.clicked.connect(self.load_csv)
        control_layout.addWidget(self.btn_load)
        
        self.lbl_status = QLabel("Status: Waiting for data...")
        self.lbl_status.setStyleSheet("color: #b0b0b0; font-style: italic;")
        self.lbl_status.setStyleSheet("color: #b0b0b0; font-style: italic;")
        control_layout.addWidget(self.lbl_status)
        
        # New Copy Button
        self.btn_copy_row = QPushButton("📋 Copy Selected Row")
        self.btn_copy_row.clicked.connect(self.copy_row_from_context)
        self.btn_copy_row.setStyleSheet("background-color: #FF9800; color: white;")
        control_layout.addWidget(self.btn_copy_row)
        
        control_layout.addStretch()
        
        # Optimization Badge
        self.lbl_opt_status = QLabel("Kaggle Optimizations: ACTIVE")
        self.lbl_opt_status.setStyleSheet("color: #00E676; font-weight: bold; border: 1px solid #00E676; padding: 4px; border-radius: 4px;")
        control_layout.addWidget(self.lbl_opt_status)

        layout.addWidget(control_group)

        # Table Card
        table_group = QGroupBox("Dataset Preview")
        table_layout = QVBoxLayout(table_group)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_context_menu)
        self.table.cellClicked.connect(self.on_table_row_clicked)
        table_layout.addWidget(self.table)
        
        layout.addWidget(table_group)

    def show_context_menu(self, pos):
        # Create a right-click menu
        menu = QMenu(self)
        copy_action = QAction("📋 Copy Row to Prediction Form", self)
        copy_action.triggered.connect(self.copy_row_from_context)
        menu.addAction(copy_action)
        
        # Show menu at cursor
        menu.exec_(self.table.mapToGlobal(pos))
        
    def copy_row_from_context(self):
        # Get selected row
        row = self.table.currentRow()
        if row >= 0:
            self.on_table_row_clicked(row, 0)
            QMessageBox.information(self, "Success", "Row Data Copied! Go to 'Price Prediction' tab and click Paste.")
        else:
            QMessageBox.warning(self, "Warning", "Please select a row first!")

    def setup_train_tab(self):
        layout = QHBoxLayout(self.tab_train)

        # Left: Settings Card
        group_settings = QGroupBox("Configuration")
        left_layout = QVBoxLayout(group_settings)
        
        self.settings = SettingsWidget() # Advanced Settings
        left_layout.addWidget(self.settings)

        self.btn_train = QPushButton("Start Optimization/Training")
        self.btn_train.setObjectName("btnTrain") # Use QSS styling
        self.btn_train.clicked.connect(self.start_training)
        left_layout.addWidget(self.btn_train)
        
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText(">> Training logs will appear here...")
        left_layout.addWidget(self.txt_log)
        
        layout.addWidget(group_settings, 1)

        # Right: Results/Plots Card
        group_results = QGroupBox("Analysis & Results")
        right_layout = QVBoxLayout(group_results)
        
        self.lbl_result = QLabel("Metrics will appear here...")
        self.lbl_result.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.lbl_result.setStyleSheet("color: #4CAF50;") # Matrix Green
        right_layout.addWidget(self.lbl_result)

        # Matplotlib Figure
        self.figure = plt.figure()
        self.canvas = FigureCanvas(self.figure)
        right_layout.addWidget(self.canvas)
        
        layout.addWidget(group_results, 2)

    def setup_predict_tab(self):
        # TR: Tahmin sekmesini oluştur (ScrollArea ile).
        from PyQt5.QtWidgets import QScrollArea, QFormLayout, QLineEdit, QComboBox
        
        layout = QVBoxLayout(self.tab_predict)
        
        # Action Card (Top - for easy access)
        action_group = QGroupBox("Fast Actions")
        action_layout = QHBoxLayout(action_group)
        
        self.btn_fill_row = QPushButton("📋 Paste/Fill from Selected Data Row")
        self.btn_fill_row.setObjectName("btnTrain") # Green style
        self.btn_fill_row.setToolTip("Select a row in 'Data Manager' tab first!")
        self.btn_fill_row.clicked.connect(self.fill_form_from_selection)
        action_layout.addWidget(self.btn_fill_row)
        
        self.btn_clear = QPushButton("Clear Form")
        self.btn_clear.clicked.connect(self.clear_form)
        action_layout.addWidget(self.btn_clear)
        
        layout.addWidget(action_group)
        
        # Input Card
        input_group = QGroupBox("Input Parameters")
        input_layout = QVBoxLayout(input_group)

        # Scroll Area for inputs
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame) # Clean look
        self.predict_inputs_widget = QWidget()
        self.predict_form = QFormLayout(self.predict_inputs_widget)
        scroll.setWidget(self.predict_inputs_widget)
        
        input_layout.addWidget(scroll)
        layout.addWidget(input_group, 3) # Take more space
        
        # Prediction Result Card
        res_group = QGroupBox("Prediction")
        res_layout = QVBoxLayout(res_group)

        self.btn_predict = QPushButton("Predict Price")
        self.btn_predict.setObjectName("btnInfo") # Reuse Blue style
        self.btn_predict.clicked.connect(self.make_prediction)
        res_layout.addWidget(self.btn_predict)
        
        self.lbl_prediction_result = QLabel("Result: ?")
        self.lbl_prediction_result.setFont(QFont("Segoe UI", 16, QFont.Bold))
        self.lbl_prediction_result.setAlignment(Qt.AlignCenter)
        self.lbl_prediction_result.setStyleSheet("color: #2196F3;")
        res_layout.addWidget(self.lbl_prediction_result)
        
        layout.addWidget(res_group, 1)

        self.input_fields = {}
        self.selected_row_data = None

    def clear_form(self):
        for w in self.input_fields.values():
            if isinstance(w, QLineEdit):
                w.clear()
            # Combobox default usually fine

    def on_table_row_clicked(self, row, col):
        # Capture data when row clicked
        if self.dm.df is not None:
            self.selected_row_data = self.dm.df.iloc[row].to_dict()
            self.lbl_status.setText(f"Row {row+1} Copied! Go to 'Price Prediction' and click Paste.")

    def fill_form_from_selection(self):
        if not self.selected_row_data:
            QMessageBox.information(self, "Info", "Please select a row in the 'Data Manager' tab first.")
            return
            
        try:
            data = self.selected_row_data
            for col, widget in self.input_fields.items():
                if col in data:
                    val = data[col]
                    if isinstance(widget, QComboBox):
                        # Find and set index
                        idx = widget.findText(str(val))
                        if idx >= 0:
                            widget.setCurrentIndex(idx)
                    elif isinstance(widget, QLineEdit):
                        # Force string conversion and handle None
                        if val is None: val = ""
                        widget.setText(str(val))
            
            # Update result label to indicate ready
            self.lbl_prediction_result.setText("Data Filled. Click Predict.")
            
        except Exception as e:
            self.log(f"Fill Error: {e}")
            QMessageBox.critical(self, "Fill Error", str(e))

    def populate_predict_tab(self):
        # TR: Yüklenen veriye göre tahmin alanlarını dinamik olarak oluştur.
        while self.predict_form.count():
            item = self.predict_form.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.input_fields = {}

        if self.dm.df is None:
            return

        from PyQt5.QtWidgets import QLineEdit, QComboBox
        
        df = self.dm.df
        t = self.tr_map[self.current_lang]
        for col in df.columns:
            if col == 'price' or col == 'car_ID':
                continue
                
            # Translate label
            label_text = t["cols"].get(col, col) # Fallback to col name if not found
            label = QLabel(label_text)
            
            # Check if categorical in original df
            if df[col].dtype == 'object':
                widget = QComboBox()
                unique_vals = df[col].astype(str).unique()
                widget.addItems(sorted(unique_vals))
            else:
                widget = QLineEdit()
                widget.setPlaceholderText("0")
                
            self.predict_form.addRow(label, widget)
            self.input_fields[col] = widget

    def make_prediction(self):
        # TR: Girilen verilerle fiyat tahmini yap.
        t = self.tr_map[self.current_lang]
        if self.trainer.model is None:
            QMessageBox.warning(self, t["err_error"], t["warn_no_model"])
            return
            
        input_data = {}
        try:
            from PyQt5.QtWidgets import QLineEdit
            for col, widget in self.input_fields.items():
                if isinstance(widget, QLineEdit):
                    val = widget.text()
                    if not val: val = "0"
                    # Try converting to float, but allow strings (for categorical inputs entered as text)
                    try:
                        input_data[col] = float(val)
                    except ValueError:
                        input_data[col] = val
                else: # ComboBox
                    input_data[col] = widget.currentText()
            
            # Prediction
            result = self.trainer.predict_price(input_data)
            
            # Localize result text
            lbl = t["lbl_pred_price"]
            
            if isinstance(result, dict):
                price = result.get("price", 0.0)
                low = result.get("low", 0.0)
                high = result.get("high", 0.0)
                method = result.get("uncertainty_method", "Standard")
                
                # COMMERCIAL GRADE UI
                # Display Price + Confidence Range
                text = (f"{lbl}: ${price:,.2f}\n"
                        f"-----------------------------\n"
                        f"📉 Range (90%): ${low:,.2f} - ${high:,.2f}\n"
                        f"📊 Method: {method}")
                self.lbl_prediction_result.setText(text)
            else:
                # Fallback for old style (float)
                self.lbl_prediction_result.setText(f"{lbl}: ${result:,.2f}")
            
        except Exception as e:
            QMessageBox.critical(self, t["err_error"], str(e))

    def load_csv(self):
        # TR: Dosya yükleme diyaloğu.
        fname, _ = QFileDialog.getOpenFileName(self, 'Open CSV', '', 'CSV Files (*.csv)')
        if fname:
            success, msg = self.dm.load_data(fname)
            if success:
                self.lbl_status.setText(f"Loaded: {fname}")
                self.show_data_preview()
                
                # Preprocess immediately
                p_success, p_msg = self.dm.preprocess_data()
                if p_success:
                    self.log(f"Data Preprocessing: {p_msg}")
                    # Populate Prediction Tab
                    self.populate_predict_tab()
                else:
                    self.log(f"Preprocessing Error: {p_msg}")
            else:
                self.lbl_status.setText(f"Error: {msg}")

    def show_data_preview(self):
        df = self.dm.get_data_preview()
        if df is not None:
            # Add extra column for Action
            self.table.setColumnCount(len(df.columns) + 1)
            self.table.setRowCount(len(df.index))
            
            # Headers (Actions first)
            headers = ["COPY"] + list(df.columns)
            self.table.setHorizontalHeaderLabels(headers)
            
            for i in range(len(df.index)):
                # Action Button
                btn_copy = QPushButton("Copy")
                btn_copy.setCursor(Qt.PointingHandCursor)
                btn_copy.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; padding: 2px;")
                # Use default arg/closure to capture row
                btn_copy.clicked.connect(lambda checked, r=i: self.copy_specific_row(r))
                self.table.setCellWidget(i, 0, btn_copy)

                for j in range(len(df.columns)):
                    self.table.setItem(i, j+1, QTableWidgetItem(str(df.iloc[i, j])))
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def copy_specific_row(self, row):
        # Callback for the button inside the table
        if self.dm.df is not None:
            self.selected_row_data = self.dm.df.iloc[row].to_dict()
            self.lbl_status.setText(f"✅ Row {row+1} Copied! Go to 'Price Prediction' -> Click Paste.")
            
            # Optional: Visual feedback (Flash button or something) - MessageBox is enough
            QMessageBox.information(self, "Copied", f"Row {row+1} copied successfully!\nNow go to the 'Price Prediction' tab and click Paste.")



    def start_training(self):
        # TR: Eğitimi başlat butonuna tıklandığında.
        algo = self.settings.get_selected_algorithm()
        params = self.settings.get_params()
        auto = self.settings.is_auto_optimize()
        log_target = self.settings.is_log_target()

        self.log(f"Starting Process: Algo={algo}, Auto={auto}, LogTarget={log_target}")
        self.btn_train.setEnabled(False)

        # Run in Thread
        self.worker = TrainWorker(self.trainer, algo, params, auto, log_target)
        self.worker.finished.connect(self.on_train_finished)
        self.worker.start()

    def on_train_finished(self, success, msg):
        self.btn_train.setEnabled(True)
        t = self.tr_map[self.current_lang]
        
        if success:
            self.log(f"Success: {msg}")
            # Display Metrics
            self.log(f"Success: {msg}")
            # Display Metrics
            metrics = self.trainer.metrics
            
            # Map metric keys to translated values
            display_text = t['msg_train_success'] + "\n"
            
            # Helper to safely get value and translate key
            
            # CV Score
            if 'CV Score (Mean)' in metrics:
                display_text += f"{t['lbl_cv_score']} {metrics['CV Score (Mean)']}\n"
            
            # R2
            # Key might vary slightly (R2 Score (Test) or just R2 Score) - check logic/model_trainer
            r2_val = metrics.get('R2 Score (Test)', metrics.get('R2 Score', "N/A"))
            display_text += f"{t['lbl_r2_score']} {r2_val}\n"
            
            # MAE
            mae_val = metrics.get('MAE', "N/A")
            display_text += f"{t['lbl_mae']} {mae_val}\n"
            
            # RMSE
            rmse_val = metrics.get('RMSE', "N/A")
            display_text += f"{t['lbl_rmse']} {rmse_val}\n"

            self.lbl_result.setText(display_text)
            
            # Plot
            self.plot_results()
        else:
            self.log(f"Error: {msg}")
            QMessageBox.critical(self, t["msg_train_fail"], msg)

    def plot_results(self):
        # TR: Sonuçları grafik üzerinde göster: 1. Tahmin vs Gerçek, 2. Özellik Önemi.
        self.figure.clear()
        
        # Create subplots
        # 1. Actual vs Predicted
        ax1 = self.figure.add_subplot(121)
        y_test = self.dm.y_test
        
        # Get predictions
        raw_pred = self.trainer.model.predict(self.dm.X_test)
        
        # Inverse Log if used
        if getattr(self.trainer, 'use_log_target', False):
            import numpy as np
            y_pred = np.expm1(raw_pred)
        else:
            y_pred = raw_pred
        
        ax1.scatter(y_test, y_pred, alpha=0.6, color='#00e5ff', edgecolors='none') # Cyan for high contrast
        ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '#ffeb3b', lw=2, linestyle='--') # Yellow line
        
        t = self.tr_map[self.current_lang]
        ax1.set_xlabel(t["lbl_actual_price"], color='white')
        ax1.set_ylabel(t["lbl_pred_price"], color='white')
        ax1.set_title(t["plot_title"], color='white')
        ax1.grid(True, color='#444444', linestyle='--', alpha=0.5)

        # 2. Feature Importance (If available)
        if getattr(self.trainer, 'feature_importance', None):
            ax2 = self.figure.add_subplot(122)
            # Top 10 Features
            top_n = self.trainer.feature_importance[:10]
            
            # Translate feature names
            names = []
            for item in top_n:
                raw_name = item[0]
                # Clean name (remove _gas etc for display if desired, or keep exact)
                # Try exact match first
                tr_name = t["cols"].get(raw_name, raw_name) 
                names.append(tr_name)
                
            values = [x[1] for x in top_n]
            
            y_pos = range(len(names))
            ax2.barh(y_pos, values, align='center', color='green')
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(names)
            ax2.invert_yaxis() # Top feature on top
            ax2.set_xlabel(t["lbl_imp_axis"])
            ax2.set_title(t["lbl_feat_imp_title"])
        
        self.figure.tight_layout()
        self.canvas.draw()

    def auto_select_best_model(self):
        # TR: Otomatik model seçimini başlat.
        t = self.tr_map[self.current_lang]
        
        # Check if data is loaded
        if self.dm.df is None:
            QMessageBox.warning(self, t["err_error"], "Please load data first!")
            return

        # Show progress dialog
        self.progress = QProgressDialog("Auto-Selecting Best Model... This may take a while.", "Cancel", 0, 0, self)
        self.progress.setWindowModality(Qt.WindowModal)
        self.progress.show()
        
        # Disable button
        self.btn_auto_select.setEnabled(False)
        self.log("Starting Auto Model Selection...")

        # Start Worker
        self.auto_worker = AutoSelectWorker(self.dm, log_target=self.settings.is_log_target())
        self.auto_worker.finished.connect(self.on_auto_select_finished)
        self.auto_worker.start()

    def on_auto_select_finished(self, best_trainer, results, best_name, best_metrics):
        # TR: Otomatik seçim tamamlandığında.
        self.progress.cancel()
        self.btn_auto_select.setEnabled(True)
        
        # Update current trainer with the best one found
        self.trainer = best_trainer
        
        # Show comparison results
        self.show_comparison_dialog(results, best_name, best_metrics)
        
        # Log result
        self.log(f"Auto-Select Complete. Best Model: {best_name}")
        self.log(f"Best Metrics: {best_metrics}")
        
        # Update Results Tab
        self.on_train_finished(True, f"Auto-Select Complete! Best: {best_name}")

    # Old methods removed as they are now handled by the new implementations above.

    def show_comparison_dialog(self, results, best_name, best_metrics):
        """Display a dialog with a table of model metrics and a CV Score bar chart."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Model Comparison (Cross-Validation)")
        dialog.resize(800, 600)
        layout = QVBoxLayout(dialog)

        # 1. Warning for Small Data
        test_size = best_metrics.get("Test Size", 0)
        if test_size < 20:
            warn_lbl = QLabel(f"⚠️ <b>WARNING:</b> Test set is too small ({test_size} samples). <br>We are using <b>Cross-Validation (CV)</b> logic for reliable evaluation.")
            warn_lbl.setStyleSheet("color: orange; font-size: 14px; border: 1px solid orange; padding: 10px;")
            warn_lbl.setAlignment(Qt.AlignCenter)
            layout.addWidget(warn_lbl)

        # 2. Table
        table = QTableWidget()
        headers = ["Model", "CV Mean R²", "CV Std", "Test R²", "MAE", "RMSE"]
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(results))
        
        for row, res in enumerate(results):
            table.setItem(row, 0, QTableWidgetItem(str(res.get("Model", ""))))
            
            # CV Mean
            cv_mean = res.get("CV Score (Mean)", 0)
            table.setItem(row, 1, QTableWidgetItem(f"{cv_mean:.4f}"))
            
            # CV Std
            cv_std = res.get("CV Score (Std)", 0)
            table.setItem(row, 2, QTableWidgetItem(f"{cv_std:.4f}"))
            
            # Test R2
            test_r2 = res.get("R2 Score (Test)", 0)
            table.setItem(row, 3, QTableWidgetItem(f"{test_r2:.4f}"))
            
            table.setItem(row, 4, QTableWidgetItem(str(res.get("MAE"))))
            table.setItem(row, 5, QTableWidgetItem(str(res.get("RMSE"))))
            
            # Highlight Best
            if res.get("Model") == best_name:
                for col in range(len(headers)):
                    table.item(row, col).setBackground(Qt.green)
                    
        table.resizeColumnsToContents()
        layout.addWidget(table)

        # 3. Chart (CV Comparison)
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
        fig, ax = plt.subplots(figsize=(6,4))
        
        # Sort by CV Score for better visualization
        sorted_results = sorted(results, key=lambda x: x.get("CV Score (Mean)", 0))
        
        models = [res.get("Model", "") for res in sorted_results]
        cv_vals = [res.get("CV Score (Mean)", 0) for res in sorted_results]
        
        bars = ax.barh(models, cv_vals, color='#2196F3') # Professional Blue
        
        # Highlight best
        for i, m in enumerate(models):
            if m == best_name:
                bars[i].set_color('#00E676') # Agri Green

        ax.set_xlabel('CV Mean R² Score', color='black') # Changed to black/standard for dialog visibility
        ax.set_title(f'Model Stability Comparison (Best: {best_name})', color='black')
        ax.grid(True, axis='x', linestyle='--', alpha=0.5)
        
        canvas = FigureCanvas(fig)
        layout.addWidget(canvas)
        
        dialog.exec_()

    def log(self, text):
        self.txt_log.append(f">> {text}")
