"""Диагностический запуск EIH без Phi на исходном состоянии MESSENGER."""
import os
import traceback
import faulthandler
from contextlib import redirect_stdout, redirect_stderr

INPUT_FILE = "integration_input.npz"
END_JD = 2457027.0
OUTPUT_FILE = "eih_diagnostic_no_phi.npz"
LOG_FILE = "eih_diagnostic_worker.log"

class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    import numpy as np
    import main_simulation as dynamics

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(f"Не найден {INPUT_FILE}")
    with np.load(INPUT_FILE, allow_pickle=False) as data:
        initial_state = np.asarray(data["initial_state"], dtype=np.float64).copy()
        start_jd = float(data["start_jd"])
        original_end_jd = float(data["end_jd"])
        dt_hours = float(data["dt_hours"])
    if initial_state.shape != (6,) or not np.all(np.isfinite(initial_state)):
        raise ValueError("initial_state должен содержать 6 конечных компонент")
    if not start_jd < END_JD <= original_end_jd:
        raise ValueError(f"END_JD={END_JD} вне исходного интервала")

    # Очищаем только лог текущего диагностического запуска.
    open("eih_array_diagnostics.log", "w", encoding="utf-8").close()
    print("EIH DIAGNOSTIC: NO PHI", flush=True)
    print(f"JD {start_jd:.12f} .. {END_JD:.12f}; dt={dt_hours} h", flush=True)
    print("Начальное состояние:", initial_state, flush=True)
    result = dynamics.run_simulation(
        plot_results=False, save_plots=False, show_plots=False,
        start_jd=start_jd, end_jd=END_JD, dt_hours=dt_hours,
        compute_state_matrix_separately=True,
        spacecraft_file="msgr_final.bsp", initial_state=initial_state,
        calculate_phi=False, eih_test_repeats=0, eih_test_only=False,
    )
    matrix = result["state_matrix"]
    np.savez_compressed(
        OUTPUT_FILE,
        times=np.asarray(matrix["times"], dtype=np.float64),
        nominal_states=np.asarray(matrix["nominal_states"], dtype=np.float64),
    )
    print(f"УСПЕХ: результат сохранён в {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    with open(LOG_FILE, "w", encoding="utf-8", buffering=1) as log:
        faulthandler.enable(file=log, all_threads=True)
        tee = Tee(__import__("sys").stdout, log)
        try:
            with redirect_stdout(tee), redirect_stderr(tee):
                main()
        except BaseException:
            traceback.print_exc(file=log)
            log.flush()
            raise
