"""Изолированный процесс интегрирования MESSENGER с аварийным логированием."""

import os
import sys
import traceback
import faulthandler
from contextlib import redirect_stdout, redirect_stderr

INPUT_FILE = "integration_input.npz"
OUTPUT_FILE = "integration_output.npz"
LOG_FILE = "integration_worker.log"


def main():
    # Лог открывается до импорта NumPy/SPICE, чтобы сохранить последнюю стадию
    # даже при аварии в нативном коде.
    with open(LOG_FILE, "w", encoding="utf-8", buffering=1) as log:
        faulthandler.enable(file=log, all_threads=True)
        with redirect_stdout(log), redirect_stderr(log):
            print("WORKER START", flush=True)
            print(f"Python: {sys.executable}", flush=True)
            print(f"Рабочая папка: {os.getcwd()}", flush=True)

            import numpy as np
            import main_simulation as dynamics

            if not os.path.isfile(INPUT_FILE):
                raise FileNotFoundError(f"Не найден файл входных данных: {INPUT_FILE}")

            with np.load(INPUT_FILE, allow_pickle=False) as data:
                initial_state = np.asarray(data["initial_state"], dtype=float)
                start_jd = float(data["start_jd"])
                end_jd = float(data["end_jd"])
                dt_hours = float(data["dt_hours"])

            if initial_state.shape != (6,):
                raise ValueError("Начальное состояние должно содержать 6 компонент.")
            if not np.all(np.isfinite(initial_state)):
                raise ValueError(f"Начальное состояние содержит NaN/Inf: {initial_state}")

            print("Входное состояние [AU, AU/day]:", flush=True)
            print(np.array2string(initial_state, precision=16), flush=True)
            print(f"Интервал: {start_jd} .. {end_jd}; dt={dt_hours} h", flush=True)
            print("Импорт main_simulation завершен.", flush=True)

            if os.path.exists(OUTPUT_FILE):
                os.remove(OUTPUT_FILE)

            print("Вызов run_simulation...", flush=True)
            result = dynamics.run_simulation(
                plot_results=False,
                save_plots=False,
                show_plots=False,
                start_jd=start_jd,
                end_jd=end_jd,
                dt_hours=dt_hours,
                compute_state_matrix_separately=True,
                spacecraft_file="msgr_final.bsp",
                initial_state=initial_state,
            )
            print("run_simulation завершился.", flush=True)

            state_matrix = result.get("state_matrix")
            if state_matrix is None:
                raise RuntimeError("main_simulation не вернул матрицу перехода состояния.")

            print("Сохранение integration_output.npz...", flush=True)
            np.savez_compressed(
                OUTPUT_FILE,
                times=np.asarray(result["times"], dtype=float),
                position_differences=np.asarray(result["position_differences"], dtype=float),
                state_matrix_times=np.asarray(state_matrix["times"], dtype=float),
                state_matrices=np.asarray(state_matrix["state_matrices"], dtype=float),
            )
            print(f"INTEGRATION_WORKER_OK: {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Повторно открываем лог для обычных Python-исключений.
        with open(LOG_FILE, "a", encoding="utf-8", buffering=1) as log:
            traceback.print_exc(file=log)
        raise
