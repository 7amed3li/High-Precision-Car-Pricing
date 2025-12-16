import sys
import os

# Fix joblib/loky warning on Windows by forcing single process
os.environ['LOKY_MAX_CPU_COUNT'] = '1'

from PyQt5.QtWidgets import QApplication
from gui.main_window import MainWindow

# TR: Uygulamanın giriş noktası (Entry Point).
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # TR: Ana pencereyi oluştur ve göster.
    from gui.styles import MIDNIGHT_THEME
    app.setStyleSheet(MIDNIGHT_THEME)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())
