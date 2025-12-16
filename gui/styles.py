
# gui/styles.py

MIDNIGHT_THEME = """
/* Global Reset & Base */
QWidget {
    background-color: #1e1e1e;
    color: #ffffff;
    font-family: 'Segoe UI', 'Roboto', sans-serif;
    font-size: 10pt;
}

/* Tooltips */
QToolTip {
    background-color: #2d2d2d;
    color: #ffffff;
    border: 1px solid #767676;
    padding: 5px;
}

/* GroupBox (Card Style) */
QGroupBox {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
    border-radius: 8px;
    margin-top: 20px; /* Leave space for title */
    padding-top: 20px; 
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top center;
    padding: 0 10px;
    color: #2196F3; /* Professional Blue */
    font-weight: bold;
    font-size: 11pt;
    background-color: #1e1e1e; /* Match global background to look floating */
}

/* Buttons */
QPushButton {
    background-color: #3d3d3d;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    color: #ffffff;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #4d4d4d;
}

QPushButton:pressed {
    background-color: #2d2d2d;
}

/* Primary Action Buttons */
QPushButton#btnInfo {
    background-color: #2196F3;
    color: white;
    font-weight: bold;
}
QPushButton#btnInfo:hover {
    background-color: #42a5f5;
}

QPushButton#btnAutoSelect {
    background-color: #4CAF50;
    color: white;
    font-weight: bold;
}
QPushButton#btnAutoSelect:hover {
    background-color: #66bb6a;
}

QPushButton#btnTrain {
    background-color: #4CAF50;
    color: white;
    font-weight: bold;
    padding: 12px;
    font-size: 11pt;
}
QPushButton#btnTrain:hover {
    background-color: #66bb6a;
}

/* Input Fields */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    padding: 6px;
    color: #ffffff;
    selection-background-color: #2196F3;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #2196F3;
}

/* Tab Widget - Modern Segmented Look */
QTabWidget::pane {
    border: 1px solid #3d3d3d;
    background-color: #1e1e1e;
    border-radius: 8px;
}

QTabBar::tab {
    background-color: #2d2d2d;
    color: #b0b0b0;
    padding: 10px 20px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #2196F3;
    color: white;
}

QTabBar::tab:hover:!selected {
    background-color: #3d3d3d;
}

/* ScrollBars (Subtle dark) */
QScrollBar:vertical {
    border: none;
    background: #1e1e1e;
    width: 10px;
    margin: 0px 0px 0px 0px;
}
QScrollBar::handle:vertical {
    background: #4d4d4d;
    min-height: 20px;
    border-radius: 5px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* Table Widget */
QTableWidget {
    background-color: #2d2d2d;
    gridline-color: #3d3d3d;
    border: none;
    border-radius: 8px;
}
QHeaderView::section {
    background-color: #3d3d3d;
    color: white;
    padding: 6px;
    border: none;
    font-weight: bold;
}
QTableWidget::item {
    padding: 5px;
}
QTableWidget::item:selected {
    background-color: #2196F3;
}

/* Log Text Area */
QTextEdit {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
    border-radius: 6px;
    color: #4CAF50; /* Matrix Green text for logs */
    font-family: 'Consolas', 'Courier New', monospace;
}
"""
