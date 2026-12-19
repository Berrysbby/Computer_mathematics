"""Сравнение номинальной траектории MESSENGER с Phi и без Phi."""

import os
import traceback
import faulthandler

INPUT_FILE = "integration_input.npz"
END_JD = 2457027.0
NO_PHI_FILE = "comparison_no_phi.npz"
WITH_PHI_FILE = "comparison_with_phi.npz"
REPORT_FILE = "phi_comparison_report.txt"


def main():
    import numpy as np
    import main_simulation as dynamics

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(f"Не найден файл {INPUT_FILE}")

    with np.load(INPUT_FILE, allow_pickle=False) as data:
        initial_state = np.asarray(data["initial_state"], dtype=np.float64).copy()
        start_jd = float(data["start_jd"])
        original_end_jd = float(data["end_jd"])
        dt_hours = float(data["dt_hours"])

    if initial_state.shape != (6,) or not np.all(np.isfinite(initial_state)):
        raise ValueError("initial_state должен содержать 6 конечных компонент.")
    if END_JD <= start_jd or END_JD > original_end_jd:
        raise ValueError(
            f"Диагностический конец {END_JD} вне исходного интервала "
            f"[{start_jd}, {original_end_jd}]."
        )

    print("СРАВНЕНИЕ ТРАЕКТОРИЙ: БЕЗ PHI / С PHI", flush=True)
    print(f"Начало JD: {start_jd:.12f}; конец JD: {END_JD:.12f}; dt: {dt_hours} ч", flush=True)
    print("Начальное состояние [AU, AU/day]:", initial_state, flush=True)

    common = dict(
        plot_results=False, save_plots=False, show_plots=False,
        start_jd=start_jd, end_jd=END_JD, dt_hours=dt_hours,
        compute_state_matrix_separately=True,
        spacecraft_file="msgr_final.bsp", initial_state=initial_state.copy(),
        eih_test_repeats=0, eih_test_only=False,
    )

    print("\n=== ЗАПУСК 1/2: БЕЗ PHI ===", flush=True)
    no_phi = dynamics.run_simulation(calculate_phi=False, **common)
    no_phi_matrix = no_phi["state_matrix"]
    times_no = np.asarray(no_phi_matrix["times"], dtype=np.float64)
    states_no = np.asarray(no_phi_matrix["nominal_states"], dtype=np.float64)
    np.savez_compressed(NO_PHI_FILE, times=times_no, nominal_states=states_no)
    print(f"Сохранено: {NO_PHI_FILE}; форма состояний: {states_no.shape}", flush=True)

    print("\n=== ЗАПУСК 2/2: С PHI ===", flush=True)
    with_phi = dynamics.run_simulation(calculate_phi=True, **common)
    with_phi_matrix = with_phi["state_matrix"]
    times_phi = np.asarray(with_phi_matrix["times"], dtype=np.float64)
    states_phi = np.asarray(with_phi_matrix["nominal_states"], dtype=np.float64)
    np.savez_compressed(WITH_PHI_FILE, times=times_phi, nominal_states=states_phi)
    print(f"Сохранено: {WITH_PHI_FILE}; форма состояний: {states_phi.shape}", flush=True)

    # Сопоставляем только действительно совпадающие эпохи, без интерполяции.
    if times_no.shape != times_phi.shape or not np.allclose(times_no, times_phi, rtol=0.0, atol=1e-12):
        raise ValueError("Контрольные эпохи двух запусков не совпадают.")
    if states_no.shape != states_phi.shape or states_no.ndim != 2 or states_no.shape[1] != 6:
        raise ValueError("Формы массивов nominal_states несовместимы.")

    difference = states_phi - states_no
    groups = {
        "Координаты (AU)": (slice(None), slice(0, 3)),
        "Скорости (AU/day)": (slice(None), slice(3, 6)),
    }
    lines = [
        "СРАВНЕНИЕ НОМИНАЛЬНЫХ СОСТОЯНИЙ MESSENGER",
        f"Интервал JD: {start_jd:.12f} .. {END_JD:.12f}",
        f"Шаг: {dt_hours} ч; контрольных эпох: {len(times_no)}",
        "Разность определена как состояние(с Phi) - состояние(без Phi).",
        "Относительная ошибка группы = max(abs(разность)) / max(abs(состояние без Phi)).",
        "",
    ]
    for label, (_, columns) in groups.items():
        delta = difference[:, columns]
        reference = states_no[:, columns]
        max_abs = float(np.max(np.abs(delta)))
        scale = float(np.max(np.abs(reference)))
        max_rel = max_abs / scale if scale > 0.0 else float("nan")
        lines.append(label)
        lines.append(f"  Максимальное абсолютное расхождение: {max_abs:.16e}")
        lines.append(f"  Максимальное относительное расхождение: {max_rel:.16e}")

    lines.extend([
        "",
        f"Максимум по всем 6 компонентам: {np.max(np.abs(difference)):.16e}",
        f"Эпоха максимального расхождения: {times_no[np.unravel_index(np.argmax(np.abs(difference)), difference.shape)[0]]:.12f}",
    ])
    report = "\n".join(lines)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(report + "\n")
    np.savez_compressed(
        "phi_comparison.npz", times=times_no,
        states_without_phi=states_no, states_with_phi=states_phi,
        difference= difference,
    )
    print("\n" + report, flush=True)
    print(f"\nОтчёт сохранён: {REPORT_FILE}", flush=True)
    print("Сводные массивы сохранены: phi_comparison.npz", flush=True)
    print("PHI_COMPARISON_OK", flush=True)


if __name__ == "__main__":
    with open("phi_comparison_worker.log", "w", encoding="utf-8", buffering=1) as log:
        faulthandler.enable(file=log, all_threads=True)
        try:
            # Дублируем вывод в лог и консоль VS Code.
            from contextlib import redirect_stdout, redirect_stderr
            class Tee:
                def __init__(self, *streams): self.streams = streams
                def write(self, value):
                    for stream in self.streams: stream.write(value); stream.flush()
                def flush(self):
                    for stream in self.streams: stream.flush()
            import sys
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                main()
        except BaseException:
            traceback.print_exc(file=log)
            log.flush()
            raise
