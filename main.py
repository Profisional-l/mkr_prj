import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *


# ========== Базовый класс для методов расчета ==========
class BaseSolver:
    """Базовый класс для всех численных методов"""

    def __init__(self):
        self.name = "Базовый метод"
        self.description = ""

    def solve(self, params):
        """
        Решение задачи
        params: словарь с параметрами
        Возвращает: (x, v, M, Q) - координаты, прогибы, моменты, силы
        """
        raise NotImplementedError("Метод должен быть переопределен")

    def get_analytical(self, params, x):
        """
        Аналитическое решение для сравнения
        Возвращает: (v, M, Q) - прогибы, моменты, силы в точках x
        """
        raise NotImplementedError("Метод должен быть переопределен")


# ========== Реализация МКР для консольной балки ==========
class MKRSolver(BaseSolver):
    """Метод конечных разностей для консольной балки"""

    def __init__(self):
        super().__init__()
        self.name = "МКР (консольная балка)"
        self.description = (
            "Метод конечных разностей для консольной балки с силой на конце"
        )

    def solve(self, params):
        L = params["L"]
        EI = params["EI"]
        P = params["P"]
        n = params["n"]

        h = L / n
        x = np.linspace(0, L, n + 1)

        # Формирование системы уравнений
        A = np.zeros((n + 1, n + 1))
        B = np.zeros(n + 1)

        # v0 = 0
        A[0, 0] = 1.0
        B[0] = 0.0

        # Уравнения для внутренних узлов (v'''' = 0)
        for i in range(1, n):
            if i == 1:
                # Учет условия v' = 0 в заделке
                A[i, 0] = -4.0
                A[i, 1] = 7.0
                A[i, 2] = -4.0
                A[i, 3] = 1.0
                B[i] = 0.0
            elif i == n - 1:
                # Учет условия M = 0 на конце
                A[i, n - 3] = 1.0
                A[i, n - 2] = -4.0
                A[i, n - 1] = 5.0
                A[i, n] = -2.0
                B[i] = 0.0
            else:
                A[i, i - 2] = 1.0
                A[i, i - 1] = -4.0
                A[i, i] = 6.0
                A[i, i + 1] = -4.0
                A[i, i + 2] = 1.0
                B[i] = 0.0

        # Условие Q = P на конце
        A[n, n - 3] = -1.0
        A[n, n - 2] = 3.0
        A[n, n - 1] = -3.0
        A[n, n] = 1.0
        B[n] = -P * h**3 / EI

        # Решение системы
        v = np.linalg.solve(A, B)

        # Вычисление моментов
        M = np.zeros(n + 1)
        for i in range(n + 1):
            if i == 0:
                M[i] = EI * (v[1] - 2 * v[0] + v[1]) / h**2
            elif i == n:
                M[i] = 0.0
            else:
                M[i] = EI * (v[i - 1] - 2 * v[i] + v[i + 1]) / h**2

        # Вычисление поперечных сил
        Q = np.zeros(n + 1)
        for i in range(n + 1):
            if i == 0:
                Q[i] = (M[1] - M[0]) / h
            elif i == n:
                Q[i] = (M[n] - M[n - 1]) / h
            else:
                Q[i] = (M[i + 1] - M[i - 1]) / (2 * h)

        return x, v, M, Q

    def get_analytical(self, params, x):
        L = params["L"]
        EI = params["EI"]
        P = params["P"]

        v = P / (6 * EI) * (3 * L * x**2 - x**3)
        M = P * (L - x)
        Q = P * np.ones_like(x)

        return v, M, Q


# ========== Класс для отрисовки графиков ==========
class MPLCanvas(FigureCanvas):
    """Виджет для отображения графиков matplotlib"""

    def __init__(self, parent=None, width=8, height=8, dpi=100):
        self.fig, self.axes = plt.subplots(3, 1, figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)

    def clear_plots(self):
        for ax in self.axes:
            ax.clear()

    def plot_results(
        self,
        x_mkr,
        v_mkr,
        M_mkr,
        Q_mkr,
        x_analyt,
        v_analyt,
        M_analyt,
        Q_analyt,
        title="",
    ):
        self.clear_plots()

        # Прогибы
        self.axes[0].plot(
            x_analyt, v_analyt, "b-", linewidth=2, label="Аналитическое решение"
        )
        self.axes[0].plot(x_mkr, v_mkr, "ro--", linewidth=2, markersize=8, label="МКР")
        self.axes[0].set_xlabel("x, м")
        self.axes[0].set_ylabel("Прогиб v, м")
        self.axes[0].set_title("Эпюра прогибов")
        self.axes[0].legend()
        self.axes[0].grid(True, alpha=0.3)

        # Моменты
        self.axes[1].plot(
            x_analyt, M_analyt, "b-", linewidth=2, label="Аналитическое решение"
        )
        self.axes[1].plot(x_mkr, M_mkr, "ro--", linewidth=2, markersize=8, label="МКР")
        self.axes[1].set_xlabel("x, м")
        self.axes[1].set_ylabel("Изгибающий момент M, кН·м")
        self.axes[1].set_title("Эпюра моментов")
        self.axes[1].legend()
        self.axes[1].grid(True, alpha=0.3)

        # Поперечные силы
        self.axes[2].plot(
            x_analyt, Q_analyt, "b-", linewidth=2, label="Аналитическое решение"
        )
        self.axes[2].plot(x_mkr, Q_mkr, "ro--", linewidth=2, markersize=8, label="МКР")
        self.axes[2].set_xlabel("x, м")
        self.axes[2].set_ylabel("Поперечная сила Q, кН")
        self.axes[2].set_title("Эпюра поперечных сил")
        self.axes[2].legend()
        self.axes[2].grid(True, alpha=0.3)

        if title:
            self.fig.suptitle(title, fontsize=14, fontweight="bold")

        self.fig.tight_layout()
        self.draw()


# ========== Главное окно программы ==========
class MainWindow(QMainWindow):
    """Главное окно приложения"""

    def __init__(self):
        super().__init__()
        self.solvers = {}  # Словарь доступных методов
        self.current_solver = None
        self.init_ui()
        self.register_solvers()

    def init_ui(self):
        self.setWindowTitle("Численные методы в сопромате")
        self.setGeometry(100, 100, 1200, 800)

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Главный layout
        main_layout = QHBoxLayout(central_widget)

        # Левая панель с параметрами
        left_panel = QWidget()
        left_panel.setMaximumWidth(350)
        left_layout = QVBoxLayout(left_panel)

        # Группа выбора метода
        method_group = QGroupBox("Выбор метода расчета")
        method_layout = QVBoxLayout()

        self.method_combo = QComboBox()
        self.method_combo.currentIndexChanged.connect(self.on_method_changed)
        method_layout.addWidget(QLabel("Метод:"))
        method_layout.addWidget(self.method_combo)

        self.method_description = QLabel("Описание метода будет здесь")
        self.method_description.setStyleSheet("""
            QLabel {
                background-color: #252525;
                color: #f8fafc;
                padding: 12px;
                border-radius: 8px;
                border: 1px solid #334155;
                font-size: 12pt;
            }
        """)
        self.method_description.setWordWrap(True)
        method_layout.addWidget(self.method_description)

        method_group.setLayout(method_layout)
        left_layout.addWidget(method_group)

        # Группа параметров задачи
        params_group = QGroupBox("Параметры задачи")
        params_layout = QGridLayout()

        params_layout.addWidget(QLabel("Длина балки L (м):"), 0, 0)
        self.L_edit = QLineEdit("4.0")
        self.L_edit.setValidator(QDoubleValidator(0.1, 100.0, 2))
        params_layout.addWidget(self.L_edit, 0, 1)

        params_layout.addWidget(QLabel("Жесткость EI (кН·м²):"), 1, 0)
        self.EI_edit = QLineEdit("1000.0")
        self.EI_edit.setValidator(QDoubleValidator(1.0, 1e6, 2))
        params_layout.addWidget(self.EI_edit, 1, 1)

        params_layout.addWidget(QLabel("Сила P (кН):"), 2, 0)
        self.P_edit = QLineEdit("10.0")
        self.P_edit.setValidator(QDoubleValidator(-1000.0, 1000.0, 2))
        params_layout.addWidget(self.P_edit, 2, 1)

        params_layout.addWidget(QLabel("Кол-во участков n:"), 3, 0)
        self.n_edit = QLineEdit("4")
        self.n_edit.setValidator(QIntValidator(4, 100))
        params_layout.addWidget(self.n_edit, 3, 1)

        params_group.setLayout(params_layout)
        left_layout.addWidget(params_group)

        # Кнопка расчета
        self.calc_button = QPushButton("Рассчитать")
        self.calc_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                padding: 10px;
                font-size: 14px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.calc_button.clicked.connect(self.calculate)
        left_layout.addWidget(self.calc_button)

        # Группа результатов
        results_group = QGroupBox("Результаты расчета")
        results_layout = QVBoxLayout()

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMaximumHeight(250)
        self.results_text.setFont(QFont("Courier", 9))
        results_layout.addWidget(self.results_text)

        results_group.setLayout(results_layout)
        left_layout.addWidget(results_group)

        # Кнопка экспорта
        self.export_button = QPushButton("Экспортировать результаты")
        self.export_button.clicked.connect(self.export_results)
        left_layout.addWidget(self.export_button)

        left_layout.addStretch()

        # Правая панель с графиками
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # Canvas для графиков
        self.canvas = MPLCanvas(self, width=8, height=8)
        self.toolbar = NavigationToolbar(self.canvas, self)

        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)

        # Добавляем панели в главный layout
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, stretch=1)

        # Статус бар
        self.statusBar().showMessage("Готов к работе")

    def register_solvers(self):
        """Регистрация доступных методов расчета"""
        # Добавляем МКР
        mkr_solver = MKRSolver()
        self.solvers[mkr_solver.name] = mkr_solver
        self.method_combo.addItem(mkr_solver.name)

        # Добавляем МКЭ
        fem_solver = FEMSolver()
        self.solvers[fem_solver.name] = fem_solver
        self.method_combo.addItem(fem_solver.name)

        # Здесь можно будет добавить другие методы
        # Например:
        # fem_solver = FEMSolver()
        # self.solvers[fem_solver.name] = fem_solver
        # self.method_combo.addItem(fem_solver.name)

        # Выбираем первый метод
        self.on_method_changed(0)

    def on_method_changed(self, index):
        """Обработчик смены метода"""
        method_name = self.method_combo.currentText()
        if method_name in self.solvers:
            self.current_solver = self.solvers[method_name]
            self.method_description.setText(self.current_solver.description)

    def get_params(self):
        """Получение параметров из полей ввода"""
        try:
            params = {
                "L": float(self.L_edit.text()),
                "EI": float(self.EI_edit.text()),
                "P": float(self.P_edit.text()),
                "n": int(self.n_edit.text()),
            }
            return params
        except ValueError as e:
            QMessageBox.warning(
                self,
                "Ошибка ввода",
                f"Проверьте правильность введенных данных:\n{str(e)}",
            )
            return None

    def calculate(self):
        """Основной расчет"""
        if self.current_solver is None:
            QMessageBox.warning(self, "Ошибка", "Метод расчета не выбран")
            return

        params = self.get_params()
        if params is None:
            return

        try:
            self.statusBar().showMessage("Выполняется расчет...")
            QApplication.processEvents()

            # Решение МКР
            x_mkr, v_mkr, M_mkr, Q_mkr = self.current_solver.solve(params)

            # Аналитическое решение (для сравнения)
            x_analyt = np.linspace(0, params["L"], 200)
            v_analyt, M_analyt, Q_analyt = self.current_solver.get_analytical(
                params, x_analyt
            )

            # Вывод результатов в таблицу
            self.display_results(x_mkr, v_mkr, M_mkr, Q_mkr, params)

            # Построение графиков
            self.canvas.plot_results(
                x_mkr,
                v_mkr,
                M_mkr,
                Q_mkr,
                x_analyt,
                v_analyt,
                M_analyt,
                Q_analyt,
                f"Сравнение аналитического решения и {self.current_solver.name}",
            )

            self.statusBar().showMessage("Расчет завершен успешно", 3000)

        except Exception as e:
            QMessageBox.critical(self, "Ошибка расчета", f"Произошла ошибка:\n{str(e)}")
            self.statusBar().showMessage("Ошибка расчета")

    def display_results(self, x, v, M, Q, params):
        """Отображение результатов в текстовом поле"""
        text = "=" * 80 + "\n"
        text += f"РЕЗУЛЬТАТЫ РАСЧЕТА: {self.current_solver.name}\n"
        text += "=" * 80 + "\n"
        text += f"Параметры: L={params['L']} м, EI={params['EI']} кН·м², P={params['P']} кН, n={params['n']}\n"
        text += "-" * 80 + "\n"
        text += f"{'Узел':<6} {'x, м':<10} {'v (МКР)':<15} {'v (аналит)':<15} {'M (МКР)':<15} {'M (аналит)':<15}\n"
        text += "-" * 80 + "\n"

        for i in range(len(x)):
            v_analyt, M_analyt, _ = self.current_solver.get_analytical(
                params, np.array([x[i]])
            )
            text += f"{i:<6} {x[i]:<10.3f} {v[i]:<15.6f} {v_analyt[0]:<15.6f} {M[i]:<15.4f} {M_analyt[0]:<15.4f}\n"

        text += "=" * 80 + "\n"
        text += "Поперечная сила Q постоянна и равна {} кН\n".format(Q[0])
        text += "=" * 80

        self.results_text.setText(text)

    def export_results(self):
        """Экспорт результатов в файл"""
        if not self.results_text.toPlainText():
            QMessageBox.warning(self, "Экспорт", "Нет данных для экспорта")
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить результаты",
            "",
            "Текстовые файлы (*.txt);;CSV файлы (*.csv)",
        )

        if filename:
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(self.results_text.toPlainText())
                self.statusBar().showMessage(f"Результаты сохранены в {filename}", 3000)
            except Exception as e:
                QMessageBox.critical(
                    self, "Ошибка", f"Не удалось сохранить файл:\n{str(e)}"
                )


# ========== Класс для будущих методов ==========
class FEMSolver(BaseSolver):
    """Метод конечных элементов (заготовка для будущего расширения)"""

    def __init__(self):
        super().__init__()
        self.name = "МКЭ (консольная балка)"
        self.description = (
            "Метод конечных элементов для консольной балки с силой на конце"
        )

    def solve(self, params):
        L = params["L"]
        EI = params["EI"]
        P = params["P"]
        n = params["n"]

        if n < 1:
            raise ValueError("Количество конечных элементов должно быть не меньше 1")

        x = np.linspace(0, L, n + 1)

        # Для балки Эйлера-Бернулли на узел приходится 2 степени свободы:
        # прогиб и угол поворота сечения.
        dof_count = 2 * (n + 1)
        stiffness = np.zeros((dof_count, dof_count))
        load = np.zeros(dof_count)

        element_length = L / n
        factor = EI / element_length**3
        k_local = factor * np.array(
            [
                [12.0, 6.0 * element_length, -12.0, 6.0 * element_length],
                [
                    6.0 * element_length,
                    4.0 * element_length**2,
                    -6.0 * element_length,
                    2.0 * element_length**2,
                ],
                [-12.0, -6.0 * element_length, 12.0, -6.0 * element_length],
                [
                    6.0 * element_length,
                    2.0 * element_length**2,
                    -6.0 * element_length,
                    4.0 * element_length**2,
                ],
            ]
        )

        # Сборка глобальной матрицы жесткости
        for element_index in range(n):
            start_node = element_index
            element_dofs = [
                2 * start_node,
                2 * start_node + 1,
                2 * (start_node + 1),
                2 * (start_node + 1) + 1,
            ]

            for local_row in range(4):
                for local_col in range(4):
                    stiffness[
                        element_dofs[local_row], element_dofs[local_col]
                    ] += k_local[local_row, local_col]

        # Концентрированная сила на свободном конце балки
        load[2 * n] = P

        # Заделка: прогиб и поворот равны нулю
        fixed_dofs = [0, 1]
        free_dofs = [index for index in range(dof_count) if index not in fixed_dofs]

        reduced_stiffness = stiffness[np.ix_(free_dofs, free_dofs)]
        reduced_load = load[free_dofs]

        displacements = np.zeros(dof_count)
        displacements[free_dofs] = np.linalg.solve(reduced_stiffness, reduced_load)

        v = displacements[0::2]

        # Момент и поперечная сила по узловым прогибам.
        # Это дает понятные эпюры в том же формате, что и у МКР.
        M = np.zeros(n + 1)
        Q = np.zeros(n + 1)

        for i in range(n + 1):
            if i == 0:
                M[i] = EI * (2.0 * v[1] - 2.0 * v[0]) / element_length**2
            elif i == n:
                M[i] = 0.0
            else:
                M[i] = EI * (v[i - 1] - 2.0 * v[i] + v[i + 1]) / element_length**2

        for i in range(n + 1):
            if i == 0:
                Q[i] = (M[1] - M[0]) / element_length
            elif i == n:
                Q[i] = (M[n] - M[n - 1]) / element_length
            else:
                Q[i] = (M[i + 1] - M[i - 1]) / (2.0 * element_length)

        return x, v, M, Q

    def get_analytical(self, params, x):
        L = params["L"]
        EI = params["EI"]
        P = params["P"]

        v = P / (6 * EI) * (3 * L * x**2 - x**3)
        M = P * (L - x)
        Q = P * np.ones_like(x)

        return v, M, Q


# ========== Запуск приложения ==========
def main():
    app = QApplication(sys.argv)

    # Установка стиля
    app.setStyle("Fusion")

    # Темная тема (опционально)
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Highlight, QColor(142, 45, 197).lighter())
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
