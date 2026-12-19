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
    # Диагностический запуск: включаем Phi на том же входном состоянии.
    # Эти значения переопределяют режим предыдущего теста без терминальных команд.
    os.environ["MESSENGER_CALCULATE_PHI"] = "1"
    os.environ["MESSENGER_EIH_TEST_ONLY"] = "0"
    os.environ["MESSENGER_EIH_TEST_REPEATS"] = "0"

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

            # Переменные окружения позволяют запускать диагностические режимы
            # без изменения least_square_method.py:
            # MESSENGER_CALCULATE_PHI=0 — только орбита, без матрицы Phi.
            # MESSENGER_EIH_TEST_REPEATS=1000 — повторный тест EIH перед интеграцией.
            calculate_phi = os.environ.get("MESSENGER_CALCULATE_PHI", "1") != "0"
            eih_test_only = os.environ.get("MESSENGER_EIH_TEST_ONLY", "0") == "1"
            eih_test_repeats = int(os.environ.get(
                "MESSENGER_EIH_TEST_REPEATS", "1000" if eih_test_only else "0"
            ))
            print(
                f"Расчёт Phi: {calculate_phi}; повторений EIH: {eih_test_repeats}; "
                f"только тест EIH: {eih_test_only}", flush=True
            )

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
                calculate_phi=calculate_phi,
                eih_test_repeats=eih_test_repeats,
                eih_test_only=eih_test_only,
            )
            print("run_simulation завершился.", flush=True)
            if result.get("eih_test_passed"):
                print("INTEGRATION_WORKER_EIH_TEST_OK", flush=True)
                return

            state_matrix = result.get("state_matrix")
            output_data = {
                "times": np.asarray(result["times"], dtype=float),
                "position_differences": np.asarray(result["position_differences"], dtype=float),
            }
            if (state_matrix is not None and
                    state_matrix.get("state_matrices") is not None):
                output_data["state_matrix_times"] = np.asarray(state_matrix["times"], dtype=float)
                output_data["state_matrices"] = np.asarray(state_matrix["state_matrices"], dtype=float)
            else:
                print("Матрица Phi отсутствует: сохранён только результат интегрирования орбиты.", flush=True)

            print("Сохранение integration_output.npz...", flush=True)
            np.savez_compressed(OUTPUT_FILE, **output_data)
            print(f"INTEGRATION_WORKER_OK: {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Повторно открываем лог для обычных Python-исключений.
        with open(LOG_FILE, "a", encoding="utf-8", buffering=1) as log:
            traceback.print_exc(file=log)
        raise
