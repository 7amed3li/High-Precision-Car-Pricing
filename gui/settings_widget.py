from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QComboBox, 
                             QLabel, QCheckBox, QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
                             QPushButton, QMessageBox, QHBoxLayout)

class SettingsWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.param_labels = {} # Store label references for translation
        
        # Documentation / Descriptions
        self.model_docs = {
            "Random Forest": {
                "en": "A robust 'forest' of Decision Trees. Good for general purpose, handles non-linear data well. Harder to overfit than a single tree.",
                "tr": "Karar Ağaçlarından (Decision Trees) oluşan güçlü bir orman. Genel kullanım için harikadır, doğrusal olmayan verileri iyi işler. Tek bir ağaca göre aşırı öğrenmeye (overfitting) daha dirençlidir."
            },
            "Gradient Boosting": {
                "en": "Builds trees sequentially, each correcting the errors of the previous one. High accuracy, but can be slower to train.",
                "tr": "Ağaçları sırayla inşa eder, her biri bir öncekinin hatalarını düzeltir. Çok yüksek doğruluk sağlar ancak eğitimi biraz yavaş olabilir."
            },
            "XGBoost": {
                "en": "Extreme Gradient Boosting. Optimized for speed and performance. A Kaggle favorite. Very efficient.",
                "tr": "Extreme Gradient Boosting. Hız ve performans için optimize edilmiştir. Veri bilimi yarışmalarının favorisidir. Çok verimlidir."
            },
            "CatBoost": {
                "en": "Optimized for categorical data. Handles categories automatically. Very stable and accurate.",
                "tr": "Kategorik veriler için özel olarak optimize edilmiştir. Kategorileri otomatik işler. Çok kararlı ve hassastır."
            },
            "LightGBM": {
                "en": "Light Gradient Boosting Machine. Extremely fast and memory efficient. Great for large datasets.",
                "tr": "Hafif Gradyan Artırma Makinesi. İnanılmaz hızlıdır ve az bellek kullanır. Büyük veri setleri için mükemmeldir."
            },
            "Linear Regression": {
                "en": "The classic statistical approach. Fits a straight line. Best for simple, linear relationships. Very fast.",
                "tr": "Klasik istatistiksel yaklaşım. Düz bir çizgi çizer. Basit ve doğrusal ilişkiler için en iyisidir. Çok hızlıdır."
            },
            "Stacking Ensemble": {
                "en": "The 'Avengers' team. Combines XGBoost, LightGBM, and Random Forest into one super-model. Highest potential accuracy.",
                "tr": "'Yenilmezler' takımı. XGBoost, LightGBM ve Random Forest modellerini tek bir süper modelde birleştirir. En yüksek doğruluk potansiyeline sahiptir."
            }
        }
        
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        # Algorithm Selection
        # TR: Algoritma Seçimi.
        self.lbl_algo = QLabel("Select Algorithm:")
        layout.addWidget(self.lbl_algo)
        
        # Horizontal layout for Combo + Info Button
        algo_layout = QHBoxLayout()
        
        self.combo_algo = QComboBox()
        self.combo_algo.addItems([
            "Random Forest", 
            "Gradient Boosting", 
            "XGBoost", 
            "CatBoost", 
            "LightGBM", 
            "Linear Regression",
            "Stacking Ensemble"
        ])
        self.combo_algo.currentIndexChanged.connect(self.update_params_ui)
        algo_layout.addWidget(self.combo_algo, 1) # Stretch 1
        
        # Info Button
        self.btn_info = QPushButton("Info / Bilgi")
        self.btn_info.setMinimumWidth(130) # Use minimum width to accommodate text
        self.btn_info.setObjectName("btnInfo")
        self.btn_info.clicked.connect(self.show_algo_info)
        algo_layout.addWidget(self.btn_info, 0)
        
        layout.addLayout(algo_layout)

        # Log Target Option (New)
        # TR: Log Dönüşümü (İsteğe bağlı, bazen doğruluğu düşürebilir)
        self.chk_log_target = QCheckBox("Use Log Target (Math Trick)")
        self.chk_log_target.setChecked(False) # Default OFF
        self.chk_log_target.setToolTip("Applies Log transformation to price. Try enabling if accuracy is low.")
        layout.addWidget(self.chk_log_target)

        # Auto Optimization (existing)
        # TR: Otomatik Optimizasyon (Auto-ML).
        self.chk_auto = QCheckBox("Auto-Optimize (Best Model)")
        self.chk_auto.stateChanged.connect(self.toggle_params)
        layout.addWidget(self.chk_auto)


        # Manual Parameters Group
        # TR: Manuel Parametre Ayarları.
        self.group_params = QGroupBox("Manual Parameters")
        self.form_layout = QFormLayout()
        self.group_params.setLayout(self.form_layout)
        layout.addWidget(self.group_params)

        # Dynamic Param Widgets
        self.param_widgets = {}
        
        self.update_params_ui()

    def show_algo_info(self):
        # TR: Seçili algoritma hakkında bilgi göster.
        algo = self.combo_algo.currentText()
        
        # Detect language (Simple heuristic or passed from main? 
        # Since this is a widget, we don't know the Main Window state directly unless passed.
        # But we can default to Turkish if the label text is Turkish, or just show both).
        
        # Let's show the text based on current label content or just formatted nicely.
        # We'll assume TR if the "Select Algorithm" label is in TR, else EN.
        is_tr = "Seç" in self.lbl_algo.text() # "Algoritma Seç"
        
        lang_code = "tr" if is_tr else "en"
        
        info_text = self.model_docs.get(algo, {}).get(lang_code, "No description available.")
        
        QMessageBox.information(self, f"Info: {algo}", info_text)

    def update_params_ui(self):
        # TR: Seçilen algoritmaya göre parametre alanlarını güncelle.
        # Clear previous
        while self.form_layout.count():
            item = self.form_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.param_widgets = {}
        self.param_labels = {} 
        
        algo = self.combo_algo.currentText()
        
        if algo in ["Random Forest", "Gradient Boosting", "XGBoost", "CatBoost", "LightGBM"]:
            # N Estimators
            spin_n = QSpinBox()
            spin_n.setRange(10, 1000)
            spin_n.setValue(100)
            self._add_param_row("N Estimators (Trees):", "n_estimators", spin_n)

            # Max Depth
            spin_depth = QSpinBox()
            spin_depth.setRange(1, 100)
            spin_depth.setValue(10)
            self._add_param_row("Max Depth:", "max_depth", spin_depth)

            if algo != "Random Forest":
                # Learning Rate
                spin_lr = QDoubleSpinBox()
                spin_lr.setRange(0.001, 1.0)
                spin_lr.setSingleStep(0.01)
                spin_lr.setValue(0.1)
                self._add_param_row("Learning Rate:", "learning_rate", spin_lr)

    def _add_param_row(self, text, name, widget):
        label = QLabel(text)
        self.form_layout.addRow(label, widget)
        self.param_widgets[name] = widget
        self.param_labels[text] = label 

    def retranslate_ui(self, texts):
        # TR: Arayüz metinlerini günceller.
        self.lbl_algo.setText(texts.get("lbl_algo", "Select Algorithm:"))
        self.chk_auto.setText(texts.get("chk_auto", "Auto-Optimize (Best Model)"))
        self.chk_log_target.setText(texts.get("lbl_log_target", "Use Log Target (Math Trick)"))
        self.group_params.setTitle(texts.get("group_params", "Manual Parameters"))
        
        for i in range(self.form_layout.rowCount()):
            item = self.form_layout.itemAt(i, QFormLayout.LabelRole)
            if item:
                lbl = item.widget()
                if isinstance(lbl, QLabel):
                    txt = lbl.text()
                    if "N Estimators" in txt:
                        lbl.setText(texts.get("param_n_estimators", "N Estimators:"))
                    elif "Max Depth" in txt:
                        lbl.setText(texts.get("param_max_depth", "Max Depth:"))
                    elif "Learning Rate" in txt:
                        lbl.setText(texts.get("param_learning_rate", "Learning Rate:"))

    def toggle_params(self):
        # TR: Otomatik mod seçiliyse manuel ayarları devre dışı bırak.
        is_auto = self.chk_auto.isChecked()
        self.group_params.setEnabled(not is_auto)

    def get_selected_algorithm(self):
        return self.combo_algo.currentText()

    def is_auto_optimize(self):
        return self.chk_auto.isChecked()

    def is_log_target(self):
        return self.chk_log_target.isChecked()

    def get_params(self):
        # TR: Girilen parametre değerlerini sözlük olarak döndür.
        if self.chk_auto.isChecked():
            return None 
        
        params = {}
        for name, widget in self.param_widgets.items():
            if isinstance(widget, QSpinBox):
                params[name] = widget.value()
            elif isinstance(widget, QDoubleSpinBox):
                params[name] = widget.value()
        
        return params
    # End of SettingsWidget
