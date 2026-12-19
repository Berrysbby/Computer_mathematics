
import numpy as np
import pandas as pd
import subprocess
import sys
import io
import re
import os
from contextlib import redirect_stdout
import main_simulation as dynamics

from scipy.interpolate import interp1d


# КОНСТАНТЫ

MAX_ITER = 3
CONV_TOL = 1e-6

START_JD = 2457024.5
JD_SPICE_EPOCH = 2433282.5

DYNAMICS_SCRIPT = "main_simulation.py"
INTEGRATION_WORKER_SCRIPT = "integration_worker.py"
INTEGRATION_INPUT_FILE = "integration_input.npz"
INTEGRATION_OUTPUT_FILE = "integration_output.npz"
INTEGRATION_LOG_FILE = "integration_worker.log"
LIGHT_TIME_SCRIPT = "light_time.py"
RANGE_SCRIPT = "range_calculator.py"

ORBIT_FILE = "spacecraft_orbit.txt"
LIGHT_TIME_FILE = "light_time_results.csv"
RANGE_FILE = "range_results.csv"
STM_FILE = "state_transition_matrix.npz"




class _ProgressOnlyOutput:
    """Показывает только контрольные отметки интегрирования из прямой задачи."""

    def __init__(self):
        self.buffer = ""
        self.next_mark = 25

    def write(self, value):
        self.buffer += str(value)
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            match = re.search(r"Выполнено\s+(\d+)/(\d+)", line)
            if not match:
                continue

            completed = int(match.group(1))
            total = int(match.group(2))
            percent = 100.0 * completed / total if total else 0.0

            if self.next_mark <= 100 and percent + 1e-9 >= self.next_mark:
                print(
                    f"  Интегрирование: {self.next_mark}%",
                    file=sys.__stdout__
                )
                self.next_mark += 25

    def flush(self):
        pass


# КЛАСС ДЛЯ УТОЧНЕНИЯ ОРБИТЫ

class OrbitRefinement:

    def __init__(self):
        print("\nИНИЦИАЛИЗАЦИЯ МНК")

        # Поправки: [dx, dy, dz, dvx, dvy, dvz, bias].
        # Положение — км, скорость — км/сутки, bias — метры.
        # Скорость в км/сутки выбрана для согласования единиц с STM,
        # в которой время измеряется в сутках.
        self.beta = np.zeros(7)

        self.history = []

        # Однократная загрузка исходного состояния из SPICE.
        # Подробный диагностический вывод main_simulation здесь не нужен:
        # при отдельном запуске main_simulation.py он останется без изменений.
        with redirect_stdout(io.StringIO()):
            self._load_initial_state_from_spice()

        print(f"Начальная эпоха: JD {self.base_jd:.6f}")
        print("Исходное состояние MESSENGER получено из SPICE.")

        # Матрица перехода загружается после запуска прямой задачи
        # на каждой итерации, поскольку она зависит от текущего beta.
        self.phi_times = None
        # Верхние три строки полной матрицы Phi:
        # d(position(t)) / d(position0, velocity0).
        self.phi_r = None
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

        # beta[3:6] задана в км/сутки, а main_simulation
        # принимает скорость в AU/сутки.
        corrected_velocity = (
            self.base_velocity
            + self.beta[3:6] / dynamics.AU_KM
        )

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
            # Берем все 6 столбцов верхнего блока Phi (3x6).
            # Первые три столбца отвечают за начальное положение,
            # последние три — за начальную скорость.
            self.phi_r = var["state_matrices"][:, :3, :]

        self.phi_interp = interp1d(
            self.phi_times,
            self.phi_r,
            axis=0,
            bounds_error=False,
            fill_value="extrapolate"
        )

    # ЗАПУСК РАСЧЕТНОГО КОНВЕЙЕРА

    def run_pipeline(self):
        # Интегрирование запускается в отдельном Python-процессе.
        # Если нативная библиотека аварийно завершится, основной процесс МНК
        # останется жив и сможет вывести код завершения worker-процесса.
        initial_state = self.get_corrected_initial_state()
        end_jd = 2457028.5
        dt_hours = 0.002

        for stale_file in (INTEGRATION_OUTPUT_FILE,):
            if os.path.exists(stale_file):
                os.remove(stale_file)

        np.savez(
            INTEGRATION_INPUT_FILE,
            initial_state=initial_state,
            start_jd=START_JD,
            end_jd=end_jd,
            dt_hours=dt_hours,
        )

        print("  Запуск отдельного процесса интегрирования...")
        worker_env = os.environ.copy()
        # Ограничиваем число потоков BLAS/OpenMP в дочернем процессе.
        # Это диагностическая мера против нестабильности нативных библиотек.
        worker_env["OPENBLAS_NUM_THREADS"] = "1"
        worker_env["OMP_NUM_THREADS"] = "1"
        worker_env["MKL_NUM_THREADS"] = "1"
        worker_env["NUMEXPR_NUM_THREADS"] = "1"
        worker_env["PYTHONFAULTHANDLER"] = "1"

        if os.path.exists(INTEGRATION_LOG_FILE):
            os.remove(INTEGRATION_LOG_FILE)

        worker = subprocess.run(
            [sys.executable, "-X", "faulthandler", INTEGRATION_WORKER_SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=worker_env,
            check=False,
        )

        if worker.returncode != 0:
            print("\nОШИБКА: отдельный процесс интегрирования завершился аварийно.")
            print(f"Код завершения процесса: {worker.returncode}")
            print(f"Диагностический лог: {INTEGRATION_LOG_FILE}")
            if os.path.isfile(INTEGRATION_LOG_FILE):
                with open(INTEGRATION_LOG_FILE, "r", encoding="utf-8", errors="replace") as log:
                    log_lines = log.read().splitlines()
                print("Последние сообщения интегратора:")
                for line in log_lines[-60:]:
                    print(f"  {line}")
            else:
                print("Лог worker не создан. Вывод процесса:")
                for line in worker.stdout.splitlines()[-30:]:
                    print(f"  {line}")
            raise RuntimeError(
                "Интегрирование не завершилось. Причину см. в integration_worker.log."
            )

        # Прогресс читаем из отдельного лога после завершения worker.
        if os.path.isfile(INTEGRATION_LOG_FILE):
            with open(INTEGRATION_LOG_FILE, "r", encoding="utf-8", errors="replace") as log:
                worker_lines = log.read().splitlines()
            next_mark = 25
            for line in worker_lines:
                match = re.search(r"Выполнено\s+(\d+)/(\d+)", line)
                if match:
                    completed, total = map(int, match.groups())
                    percent = 100.0 * completed / total if total else 0.0
                    if next_mark <= 100 and percent + 1e-9 >= next_mark:
                        print(f"  Интегрирование: {next_mark}%")
                        next_mark += 25

        if not os.path.isfile(INTEGRATION_OUTPUT_FILE):
            raise RuntimeError(
                "Worker завершился без ошибки, но не создал integration_output.npz."
            )

        with np.load(INTEGRATION_OUTPUT_FILE, allow_pickle=False) as data:
            times = data["times"].copy()
            position_differences = data["position_differences"].copy()
            state_matrix_times = data["state_matrix_times"].copy()
            state_matrices = data["state_matrices"].copy()

        # Матрица перехода для МНК должна соответствовать текущему beta.
        self._load_variational_matrices()

        # Дочерние скрипты запускаются тихо только из МНК.
        subprocess.run(
            [sys.executable, LIGHT_TIME_SCRIPT],
            check=True,
            stdout=subprocess.DEVNULL
        )
        subprocess.run(
            [sys.executable, RANGE_SCRIPT],
            check=True,
            stdout=subprocess.DEVNULL
        )

        position_differences_km = position_differences * dynamics.AU_KM
        print(
            "  Прямая задача: "
            f"{len(times)} точек, "
            f"среднее отклонение от SPICE = {position_differences_km.mean():.3f} км, "
            f"максимальное = {position_differences_km.max():.3f} км"
        )
        print(
            f"  Матрица Phi: {len(state_matrix_times)} временных точек, сохранена"
        )

        df_light = pd.read_csv(LIGHT_TIME_FILE)
        print(
            f"  Light-time: обработано {len(df_light)} наблюдений, "
            f"результат сохранен в {LIGHT_TIME_FILE}"
        )

        df_range = pd.read_csv(RANGE_FILE)
        differences = df_range["difference_m"].to_numpy(dtype=float)

        # Диагностический вывод первых наблюдений и рассчитанных дальностей.
        print("\n  ПЕРВЫЕ 10 ДАЛЬНОСТЕЙ:")
        print(
            "  № | DSS | Наблюдаемая, км | Рассчитанная, км | "
            "Разность (расч.-набл.), м"
        )

        df_light_for_print = df_light
        rows_to_print = min(10, len(df_range), len(df_light_for_print))

        for i in range(rows_to_print):
            range_row = df_range.iloc[i]
            light_row = df_light_for_print.iloc[i]

            station_id = light_row.get(
                "station_id",
                range_row.get("station_id", "н/д")
            )
            observed_km = float(range_row["observed_range_m"]) / 1000.0
            computed_km = float(range_row["computed_range_m"]) / 1000.0
            difference_m = float(range_row["difference_m"])

            print(
                f"  {i + 1:2d} | {str(station_id):>6} | "
                f"{observed_km:16.6f} | {computed_km:16.6f} | "
                f"{difference_m:22.3f}"
            )

        if len(df_range):
            observed_ranges_m = df_range["observed_range_m"].to_numpy(dtype=float)
            computed_ranges_m = df_range["computed_range_m"].to_numpy(dtype=float)

            print("\n  Статистика наблюдаемых дальностей:")
            print(
                f"    min = {observed_ranges_m.min() / 1000.0:.6f} км, "
                f"max = {observed_ranges_m.max() / 1000.0:.6f} км, "
                f"среднее = {observed_ranges_m.mean() / 1000.0:.6f} км"
            )
            print(
                f"    Рассчитанные: min = {computed_ranges_m.min() / 1000.0:.6f} км, "
                f"max = {computed_ranges_m.max() / 1000.0:.6f} км"
            )

        if len(differences):
            print(
                f"  Дальности: {len(differences)} наблюдений, "
                f"среднее = {differences.mean():.3f} м, "
                f"min = {differences.min():.3f} м, "
                f"max = {differences.max():.3f} м, "
                f"RMS = {np.sqrt(np.mean(differences ** 2)):.3f} м"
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
        phi_r = self.phi_interp(t2_jd)

        # Производные рассчитанной дальности по шести компонентам
        # начального состояния.
        # beta: положение [км], скорость [км/сутки].
        # STM: положение [AU], скорость [AU/сутки].
        # При переходе km -> AU и обратно множитель AU_KM сокращается;
        # перевод результата из км в метры дает множитель 1000.
        state_partials = -1000.0 * (e @ phi_r)

        # Последний параметр — постоянное смещение дальности в метрах.
        return np.hstack((state_partials, 1.0))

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

        if n < 7:
            raise ValueError(
                "Для уточнения шести компонент состояния и bias "
                "нужно не менее 7 наблюдений."
            )

        A = np.zeros((n, 7))
        # Учитываем уже накопленное постоянное смещение дальности.
        residuals = (
            df_range["difference_m"].to_numpy(dtype=float)
            + self.beta[6]
        )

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
        # Строгое решение по нормальным уравнениям:
        # (A.T @ A) @ delta = -A.T @ residuals.
        # Веса и регуляризация не используются.
        normal_matrix = A.T @ A
        # difference_m = computed_range - observed_range.
        # Поэтому для уменьшения невязки решаем A @ delta = -residuals.
        right_hand_side = -(A.T @ residuals)

        # Разложение Холецкого: A.T @ A = L @ L.T.
        # Затем решаются две треугольные системы.
        L = np.linalg.cholesky(normal_matrix)
        y = np.linalg.solve(L, right_hand_side)
        delta = np.linalg.solve(L.T, y)

        return delta

    # ОСНОВНОЙ ЦИКЛ УТОЧНЕНИЯ

    def refine_orbit(self):
        print("\nНАЧАЛО УТОЧНЕНИЯ ОРБИТЫ")

        for k in range(MAX_ITER):
            print(f"\nИтерация {k + 1}/{MAX_ITER}")

            self.run_pipeline()

            A, residuals, rms = self.build_jacobian_and_residuals()
            delta = self.solve_normal_equations(A, residuals)

            print(f"  RMS до поправки: {rms:.3f} м")
            print(
                "  Поправки: "
                f"dx={delta[0]:.6f} км, "
                f"dy={delta[1]:.6f} км, "
                f"dz={delta[2]:.6f} км; "
                f"dvx={delta[3] / 86400.0:.9e} км/с, "
                f"dvy={delta[4] / 86400.0:.9e} км/с, "
                f"dvz={delta[5] / 86400.0:.9e} км/с; "
                f"bias={delta[6]:.6f} м"
            )

            self.beta += delta
            self.history.append(rms)

            if np.linalg.norm(delta) < CONV_TOL:
                print("  Сходимость достигнута.")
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
    corrected_v0_km_s = (
        refiner.base_velocity * dynamics.AU_KM / 86400.0
        + result["beta"][3:6] / 86400.0
    )

    print("\nИТОГ УТОЧНЕНИЯ")
    print(f"Итераций выполнено: {result['iterations']}")
    print(f"Поправка к положению: {result['beta'][0]:.6f}, "
          f"{result['beta'][1]:.6f}, {result['beta'][2]:.6f} км")
    print("Поправка к скорости: "
          f"{result['beta'][3] / 86400.0:.9e}, "
          f"{result['beta'][4] / 86400.0:.9e}, "
          f"{result['beta'][5] / 86400.0:.9e} км/с")
    print(f"Поправка bias: {result['beta'][6]:.6f} м")
    print(f"Скорректированное положение: "
          f"{corrected_r0_km[0]:.6f}, {corrected_r0_km[1]:.6f}, "
          f"{corrected_r0_km[2]:.6f} км")
    print(f"Скорректированная скорость: "
          f"{corrected_v0_km_s[0]:.9e}, {corrected_v0_km_s[1]:.9e}, "
          f"{corrected_v0_km_s[2]:.9e} км/с")
    print(f"Итоговый RMS: {result['rms']:.3f} м")



if __name__ == "__main__":
    main()
