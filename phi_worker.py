"""Отдельный процесс для расчёта матрицы перехода MESSENGER с checkpoint/restart.

Запускать в той же папке, где находятся main_simulation.py и SPICE kernels:
    python phi_worker.py --start-jd 2457024.5 --end-jd 2457028.5 --dt-hours 0.002
После аварии повторить ту же команду: расчёт продолжится из phi_checkpoint.npz.
"""
import argparse
import os
import numpy as np
import main_simulation as sim


def build_bodies(start_jd, end_jd):
    sim.load_spice_kernels()
    cached = sim.prepare_planetary_ephemeris_cache(start_jd, end_jd)
    sim.validate_planetary_ephemeris_cache(cached, start_jd, end_jd)
    gm = {
        "Sun": sim.GM_SUN,
        "Mercury": sim.GM_MERCURY,
        "Venus": sim.GM_VENUS,
        "Earth": sim.GM_EARTH,
        "Jupiter": sim.GM_JUPITER,
    }
    bodies = {}
    for name, value in gm.items():
        p, v = cached[name]
        bodies[name] = (p, v, value)
    spacecraft_pos, spacecraft_vel = sim.make_spice_interpolators("-236", find_neighbour=True)
    bodies["Spacecraft"] = (spacecraft_pos, spacecraft_vel, 0.0)
    return bodies, spacecraft_pos, spacecraft_vel


def main():
    parser = argparse.ArgumentParser(description="Расчёт матрицы Phi с восстановлением из контрольной точки")
    parser.add_argument("--start-jd", type=float, default=2457024.5)
    parser.add_argument("--end-jd", type=float, default=2457028.5)
    parser.add_argument("--dt-hours", type=float, default=0.002)
    parser.add_argument("--checkpoint", default="phi_checkpoint.npz")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--output", default="state_transition_matrix.csv")
    parser.add_argument("--no-resume", action="store_true", help="не загружать существующую контрольную точку")
    parser.add_argument("--initial-state", default=None,
                        help="6 чисел через запятую: x,y,z,vx,vy,vz в AU и AU/day")
    args = parser.parse_args()

    if args.end_jd <= args.start_jd:
        parser.error("--end-jd должен быть больше --start-jd")
    if args.dt_hours <= 0 or args.checkpoint_every < 1:
        parser.error("Шаг и интервал контрольных точек должны быть положительными")

    bodies, spacecraft_pos, spacecraft_vel = build_bodies(args.start_jd, args.end_jd)
    mercury_pos = bodies["Mercury"][0]
    mercury_vel = bodies["Mercury"][1]
    if args.initial_state:
        initial = np.asarray([float(x) for x in args.initial_state.split(",")], dtype=float)
        if initial.shape != (6,):
            parser.error("--initial-state должен содержать ровно 6 чисел")
        r0, v0 = initial[:3], initial[3:]
    else:
        r0 = spacecraft_pos(args.start_jd) - mercury_pos(args.start_jd)
        v0 = spacecraft_vel(args.start_jd) - mercury_vel(args.start_jd)

    print("\nPHI WORKER: отдельный процесс расчёта матрицы перехода")
    print(f"JD: {args.start_jd:.12f} -> {args.end_jd:.12f}; dt={args.dt_hours} h")
    print("Модель EIH 1PN и схема DP8 импортируются без изменения из main_simulation.py")
    sim.compute_state_transition_matrix(
        r0=r0, v0=v0,
        start_jd=args.start_jd,
        end_jd=args.end_jd,
        dt_hours=args.dt_hours,
        bodies=bodies,
        output_file=args.output,
        calculate_phi=True,
        checkpoint_file=args.checkpoint,
        checkpoint_every_steps=args.checkpoint_every,
        resume=not args.no_resume,
    )
    print("\nРасчёт Phi завершён.")


if __name__ == "__main__":
    main()
