
import numpy as np
import pandas as pd
import subprocess
import sys
import main_simulation as dynamics

from scipy.linalg import solve
from scipy.interpolate import interp1d


# КОНСТАНТЫ

MAX_ITER = 3
CONV_TOL = 1e-6
LAMBDA_INIT = 0.01

START_JD = 2457024.5
JD_SPICE_EPOCH = 2433282.5

DYNAMICS_SCRIPT = "main_simulation.py"
LIGHT_TIME_SCRIPT = "light_time.py"
RANGE_SCRIPT = "range_calculator.py"

ORBIT_FILE = "spacecraft_orbit.txt"
LIGHT_TIME_FILE = "light_time_results.csv"
RANGE_FILE = "range_results.csv"
STM_FILE = "state_transition_matrix.npz"


# КЛАСС ДЛЯ УТОЧНЕНИЯ ОРБИТЫ

class OrbitRefinement:

    def __init__(self):
        print("\nИНИЦИАЛИЗАЦИЯ ОРБИТЫ...\n")

        # Поправки: [dx, dy, dz, bias].
        # Координатные поправки — в километрах,
        # смещение дальности — в метрах.
        self.beta = np.zeros(4)

        self.lambda_val = LAMBDA_INIT
        self.history = []

        # Однократная загрузка исходного состояния из SPICE.
        self._load_initial_state_from_spice()

        # Матрица перехода загружается после запуска прямой задачи
        # на каждой итерации, поскольку она зависит от текущего beta.
        self.phi_times = None
        self.phi_rr = None
        self.phi_interp = None

    # ЗАГРУЗКА ИСХОДНОГО СОСТОЯНИЯ ИЗ SPICE

    def _load_initial_state_from_spice(self):
        print("Загрузка исходного состояния MESSENGER из SPICE...")

        dynamics.load_spice_kernels()

        # Барицентрические состояния относительно SSB.
        sc_pos, sc_vel, _ = dynamics.get_spice_state(
            "-236",
            START_JD,
            find_neighbour=True
        )

        mercury_pos, mercury_vel, _ = dynamics.get_spice_state(
            "199",
            START_JD
        )

        # Переход к состоянию MESSENGER относительно Меркурия.
        self.base_position = sc_pos - mercury_pos
        self.base_velocity = sc_vel - mercury_vel

        self.base_jd = START_JD

        print("\nИсходное состояние получено из SPICE.")
        print(f"Начальная дата JD: {self.base_jd:.6f}")

        print("\nПоложение MESSENGER относительно Меркурия:")
        print(f"  X = {self.base_position[0] * dynamics.AU_KM:.6f} км")
        print(f"  Y = {self.base_position[1] * dynamics.AU_KM:.6f} км")
        print(f"  Z = {self.base_position[2] * dynamics.AU_KM:.6f} км")

        print("\nСкорость MESSENGER относительно Меркурия:")
        print(f"  VX = {self.base_velocity[0]:.12e} AU/day")
        print(f"  VY = {self.base_velocity[1]:.12e} AU/day")
        print(f"  VZ = {self.base_velocity[2]:.12e} AU/day")

    # ПОЛУЧЕНИЕ СКОРРЕКТИРОВАННОГО СОСТОЯНИЯ

    def get_corrected_initial_state(self):
        """
        Возвращает состояние MESSENGER с учетом поправок beta.

        Положение задается в AU, скорость — в AU/day.
        Исходное состояние SPICE не изменяется.
        """

        corrected_position = (
            self.base_position
            + self.beta[:3] / dynamics.AU_KM
        )

        corrected_velocity = self.base_velocity.copy()

        return np.concatenate((
            corrected_position,
            corrected_velocity
        ))

    # ЗАГРУЗКА МАТРИЦ ВАРИАЦИЙ

    def _load_variational_matrices(self):
        if not __import__("os").path.isfile(STM_FILE):
            raise FileNotFoundError(
                f"Не найден файл матрицы перехода: {STM_FILE}"
            )

        with np.load(STM_FILE) as var:
            self.phi_times = var["times"]
            self.phi_rr = var["state_matrices"][:, :3, :3]

        self.phi_interp = interp1d(
            self.phi_times,
            self.phi_rr,
            axis=0,
            bounds_error=False,
            fill_value="extrapolate"
        )

    # ЗАПУСК РАСЧЕТНОГО КОНВЕЙЕРА

    def run_pipeline(self):
        # Передаем в прямую задачу состояние с поправками текущей итерации.
        initial_state = self.get_corrected_initial_state()

        # Прямая задача теперь за один проход интегрирует и траекторию,
        # и матрицу перехода; планетные эфемериды повторно берутся из кэша.
        dynamics.run_simulation(
            plot_results=False,
            save_plots=False,
            show_plots=False,
            start_jd=START_JD,
            end_jd=2457028.5,
            dt_hours=0.002,
            compute_state_matrix_separately=True,
            spacecraft_file="msgr_final.bsp",
            initial_state=initial_state
        )

        # Загружаем матрицу, рассчитанную именно для переданного состояния.
        self._load_variational_matrices()

        subprocess.run(
            [sys.executable, LIGHT_TIME_SCRIPT],
            check=True
        )

        subprocess.run(
            [sys.executable, RANGE_SCRIPT],
            check=True
        )

    # ПОЛОЖЕНИЕ НАЗЕМНОЙ СТАНЦИИ

    def _station_position(self, station_id):
        # Пока используется прежний фиксированный вектор станции.
        # Координаты заданы в км.
        return np.array([-2353.621, -4641.341, 3677.052]) / dynamics.AU_KM

    # ВЫЧИСЛЕНИЕ ОДНОЙ СТРОКИ ЯКОБИАНА

    def compute_jacobian_row(self, i, df_light, pos_interp):
        row = df_light.iloc[i]

        t2_jd = (
            JD_SPICE_EPOCH
            + row["t2_tdb_seconds"] / 86400.0
        )

        r_sc = pos_interp(t2_jd)
        r_st = self._station_position(row["station_id"])

        rho = r_st - r_sc
        distance = np.linalg.norm(rho)

        if distance == 0:
            raise ValueError("Расстояние между станцией и КА равно нулю.")

        e = rho / distance
        phi = self.phi_interp(t2_jd)

        d_r0 = -e @ phi

        return np.hstack((d_r0, 1.0))

    # ПОСТРОЕНИЕ ЯКОБИАНА И ВЕКТОРА НЕВЯЗОК

    def build_jacobian_and_residuals(self):
        df_range = pd.read_csv(RANGE_FILE)
        df_light = pd.read_csv(LIGHT_TIME_FILE)

        if len(df_range) != len(df_light):
            raise ValueError(
                "Количество строк в range_results.csv "
                "и light_time_results.csv не совпадает."
            )

        with open(ORBIT_FILE, "r") as file:
            content = file.read()

        start = content.find("$$SOE")
        end = content.find("$$EOE")

        if start == -1 or end == -1 or end <= start:
            raise RuntimeError(
                f"В файле {ORBIT_FILE} отсутствует корректный блок $$SOE / $$EOE."
            )

        data = []

        for line in content[start + 5:end].splitlines():
            line = line.strip()

            if not line:
                continue

            parts = [
                float(value)
                for value in line.split(",")
                if value.strip()
            ]

            if len(parts) >= 4:
                data.append(parts)

        if not data:
            raise RuntimeError("В файле орбиты отсутствуют данные.")

        data = np.asarray(data)

        times = data[:, 0]
        positions = data[:, 1:4]

        pos_interp = interp1d(
            times,
            positions,
            axis=0,
            bounds_error=False,
            fill_value="extrapolate"
        )

        n = len(df_range)

        A = np.zeros((n, 4))
        residuals = df_range["difference_m"].values

        for i in range(n):
            A[i] = self.compute_jacobian_row(
                i,
                df_light,
                pos_interp
            )

        rms = np.sqrt(np.mean(residuals ** 2))

        return A, residuals, rms

    # РЕШЕНИЕ НОРМАЛЬНЫХ УРАВНЕНИЙ

    def solve_normal_equations(self, A, residuals):
        N = A.T @ A + self.lambda_val * np.eye(4)
        g = A.T @ residuals

        return solve(N, g)

    # ОСНОВНОЙ ЦИКЛ УТОЧНЕНИЯ

    def refine_orbit(self):
        print("\nНАЧАЛО УТОЧНЕНИЯ ОРБИТЫ\n")

        for k in range(MAX_ITER):
            print(f"ИТЕРАЦИЯ {k + 1}/{MAX_ITER}")

            self.run_pipeline()

            A, residuals, rms = self.build_jacobian_and_residuals()

            delta = self.solve_normal_equations(A, residuals)

            print(f"  RMS = {rms:.3f} м")
            print(f"  Δbeta = {delta}")

            self.beta += delta
            self.history.append(rms)

            if np.linalg.norm(delta) < CONV_TOL:
                print("Сходимость достигнута.")
                break

        return {
            "beta": self.beta.copy(),
            "rms": rms,
            "iterations": len(self.history)
        }


# ЗАПУСК ПРОГРАММЫ

def main():
    refiner = OrbitRefinement()
    result = refiner.refine_orbit()

    corrected_r0_km = (
        refiner.base_position * dynamics.AU_KM
        + result["beta"][:3]
    )

    print("\nФИНАЛ:")

    print(
        f"Исходное положение из SPICE: "
        f"{refiner.base_position * dynamics.AU_KM} км"
    )

    print(f"Поправка к положению: {result['beta'][:3]} км")
    print(f"Скорректированное положение: {corrected_r0_km} км")
    print(f"bias = {result['beta'][3]} м")
    print(f"RMS = {result['rms']} м")
    print(f"iterations = {result['iterations']}")


if __name__ == "__main__":
    main()
