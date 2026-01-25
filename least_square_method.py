import numpy as np
import pandas as pd
import os
import subprocess
from scipy.linalg import solve
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings("ignore")


# КОНСТАНТЫ


MAX_ITER = 10
CONV_TOL = 1e-6

LAMBDA_INIT = 0.01

JD_SPICE_EPOCH = 2433282.5


DYNAMICS_SCRIPT = "main_simulation.py"
LIGHT_TIME_SCRIPT = "light_time.py"
RANGE_SCRIPT = "range_calculator.py"

STATE_FILE = os.path.join("jpl_data", "messenger.txt")
ORBIT_FILE = "messenger_orbit.txt"
LIGHT_TIME_FILE = "light_time_results.csv"
RANGE_FILE = "range_results.csv"
STM_FILE = "state_transition_matrix.npz"


# КЛАСС ДЛЯ УТОЧНЕНИЯ ОРБИТЫ


class OrbitRefinement:

    def __init__(self):
        print("\nИНИЦИАЛИЗАЦИЯ ОРБИТЫ...")
        self.beta = np.zeros(4)  # [x0, y0, z0, bias]
        self.lambda_val = LAMBDA_INIT
        self.history = []
        self.first_run = True
        self._read_initial_state()
        self._load_variational_matrices()

    # ЧТЕНИЕ НАЧАЛЬНОГО СОСТОЯНИЯ
    def _read_initial_state(self):
        print(f"Чтение файла: {STATE_FILE}")
        with open(STATE_FILE, "r") as f:
            content = f.read()

        start = content.find("$$SOE")
        end = content.find("$$EOE")
        if start == -1 or end == -1:
            raise RuntimeError("messenger.txt: нет блока $$SOE / $$EOE")

        lines = content[start+5:end].splitlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 8:
                try:
                    jd = float(parts[0])
                    x = float(parts[2])
                    y = float(parts[3])
                    z = float(parts[4])
                    self.beta[:3] = [x, y, z]
                    self.beta[3] = 0.0
                    print(f"Начальные координаты: {self.beta[:3]}, bias = {self.beta[3]}")
                    return
                except Exception:
                    continue
        raise RuntimeError("Не удалось найти подходящую строку с координатами")

    # ЗАГРУЗКА МАТРИЦ ВАРИАЦИЙ
    def _load_variational_matrices(self):
        var = np.load(STM_FILE)
        self.phi_times = var["times"]
        self.phi_rr = var["state_matrices"][:, :3, :3]
        self.phi_interp = interp1d(
            self.phi_times, self.phi_rr, axis=0, bounds_error=False, fill_value="extrapolate"
        )

    # ЗАПИСЬ ОБНОВЛЁННОГО СОСТОЯНИЯ
    def write_state_file(self):
        if self.first_run:
            target_file = STATE_FILE
            self.first_run = False
            print(f"Используется оригинальный файл: {target_file}")
        else:
            target_file = os.path.join("jpl_data", "messenger_copy.txt")
            if not os.path.exists(target_file):
                import shutil
                shutil.copy(STATE_FILE, target_file)
            with open(target_file, "r") as f:
                lines = f.readlines()
            start_idx = None
            end_idx = None
            for i, line in enumerate(lines):
                if "$$SOE" in line:
                    start_idx = i
                if "$$EOE" in line:
                    end_idx = i
            if start_idx is None or end_idx is None:
                raise RuntimeError("messenger_copy.txt: нет блока $$SOE / $$EOE")
            for i in range(start_idx+1, end_idx):
                line = lines[i].strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) >= 8:
                    parts[2] = f"{self.beta[0]:.9f}"
                    parts[3] = f"{self.beta[1]:.9f}"
                    parts[4] = f"{self.beta[2]:.9f}"
                    lines[i] = ", ".join(parts) + "\n"
                    break
            with open(target_file, "w") as f:
                f.writelines(lines)

    def run_pipeline(self):
        subprocess.run(["python", DYNAMICS_SCRIPT], check=True)
        subprocess.run(["python", LIGHT_TIME_SCRIPT], check=True)
        subprocess.run(["python", RANGE_SCRIPT], check=True)


    # ПОЗИЦИЯ СТАНЦИИ 
    def _station_position(self, station_id):
        return np.array([-2353.621, -4641.341, 3677.052])

    # ВЫЧИСЛЕНИЕ ОДНОЙ СТРОКИ ЯКОБИАНА
    def compute_jacobian_row(self, i, df_light, pos_interp):
        row = df_light.iloc[i]
        t2_jd = JD_SPICE_EPOCH + row["t2_tdb_seconds"] / 86400.0
        r_sc = pos_interp(t2_jd)
        r_st = self._station_position(row["station_id"])
        rho = r_st - r_sc
        e = rho / np.linalg.norm(rho)
        Phi = self.phi_interp(t2_jd)
        d_r0 = -e @ Phi
        return np.hstack([d_r0, 1.0])

    def build_jacobian_and_residuals(self):
        df_range = pd.read_csv(RANGE_FILE)
        df_light = pd.read_csv(LIGHT_TIME_FILE)

        with open(ORBIT_FILE, "r") as f:
            content = f.read()
        start = content.find("$$SOE")
        end = content.find("$$EOE")
        data = []
        for line in content[start+5:end].splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [float(x) for x in line.split(",") if x.strip() != '']
            if len(parts) >= 4:
                data.append(parts)
        data = np.array(data)
        times = data[:, 0]
        pos = data[:, 1:4]
        pos_interp = interp1d(times, pos, axis=0, bounds_error=False, fill_value="extrapolate")

        n = len(df_range)
        A = np.zeros((n, 4))
        r = df_range["difference_m"].values
        for i in range(n):
            A[i] = self.compute_jacobian_row(i, df_light, pos_interp)
        rms = np.sqrt(np.mean(r**2))
        return A, r, rms

    # РЕШЕНИЕ НОРМАЛЬНЫХ УРАВНЕНИЙ
    def solve_normal_equations(self, A, r):
        N = A.T @ A + self.lambda_val * np.eye(4)
        g = A.T @ r
        return solve(N, g)


    # ОСНОВНОЙ ЦИКЛ УТОЧНЕНИЯ
    def refine_orbit(self):
        print("\nНАЧАЛО УТОЧНЕНИЯ ОРБИТЫ\n")
        for k in range(MAX_ITER):
            print(f"ИТЕРАЦИЯ {k+1}/{MAX_ITER}")
            self.write_state_file()
            self.run_pipeline()
            A, r, rms = self.build_jacobian_and_residuals()
            delta = self.solve_normal_equations(A, r)
            print(f"  RMS = {rms:.3f} м, Δbeta = {delta}")
            self.beta += delta
            self.history.append(rms)
            if np.linalg.norm(delta) < CONV_TOL:
                print(" Сходимость достигнута")
                break
        return {"beta": self.beta, "rms": rms, "iterations": len(self.history)}


def main():
    refiner = OrbitRefinement()
    result = refiner.refine_orbit()
    print("\nФИНАЛ:")
    print(f"r0 = {result['beta'][:3]} км")
    print(f"bias = {result['beta'][3]} м")
    print(f"RMS = {result['rms']} м")
    print(f"iterations = {result['iterations']}")

if __name__ == "__main__":
    main()
