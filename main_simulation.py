import numpy as np
from scipy.interpolate import interp1d
import os
import matplotlib.pyplot as plt
import csv

# 1. КОНСТАНТЫ

GM_SUN     = 1.3271244004193938e11     # км^3 / c^2
GM_MERCURY = GM_SUN * 1.6601e-7
GM_EARTH   = GM_SUN * 3.0034896e-6
GM_VENUS   = GM_SUN * 2.4478383e-6
GM_JUPITER = GM_SUN * 9.547919e-4


R_MERCURY = 2439.7                     # км
AU_KM     = 1.495978707e8              # км


# 2. ЗАГРУЗКА JPL (SSB)

def load_jpl_vector_table(filename, body_name):
    print(f"Загрузка {filename}...")

    with open(filename) as f:
        content = f.read()

    start = content.find('$$SOE')
    end   = content.find('$$EOE')
    if start == -1 or end == -1:
        raise ValueError(f"Не найдены маркеры $$SOE / $$EOE в файле {filename}")

    lines = content[start+5:end].strip().splitlines()
    data = []

    for line in lines:
        parts = line.split(',')
        if len(parts) < 8:
            continue
        try:
            jd = float(parts[0])
            vals = [float(p) for p in parts[2:8]]
            data.append([jd, *vals])
        except:
            continue

    if len(data) == 0:
        raise ValueError(f"Нет данных в файле {filename}")

    data  = np.array(data)
    times = data[:, 0]
    pos   = data[:, 1:4]
    vel   = data[:, 4:7]

    print(f"  Загружено {len(times)} точек")
    print(f"  Диапазон JD: {times[0]:.2f} – {times[-1]:.2f}")

    pos_i = interp1d(times, pos, axis=0, bounds_error=False, fill_value="extrapolate")
    vel_i = interp1d(times, vel, axis=0, bounds_error=False, fill_value="extrapolate")

    return pos_i, vel_i, times[0], times[-1]


# 3. ОСНОВНАЯ ДИНАМИКА
"""Вычисляет гравитационное ускорение КА от всех тел системы."""
def acceleration(r, jd, bodies):
    # положение Меркурия в SSB
    r_mer = bodies["Mercury"][0](jd)

    # положение КА в SSB
    r_sc = r_mer + r

    a = np.zeros(3)

    # центральное притяжение Меркурия
    d = np.linalg.norm(r)
    if d > 1e-6:
        a -= GM_MERCURY * r / d**3

    # возмущения от остальных тел
    for name, (pos_i, _, gm) in bodies.items():
        if name in ("Mercury", "Messenger"):
            continue

        r_i = pos_i(jd)

        dr_sc = r_i - r_sc
        dr_mer = r_i - r_mer

        d_sc = np.linalg.norm(dr_sc)
        d_mer = np.linalg.norm(dr_mer)

        if d_sc > 1e-6 and d_mer > 1e-6:
            a += gm * (dr_sc / d_sc**3 - dr_mer / d_mer**3)

    return a


def rk4_step(r, v, jd, dt_days, bodies):
    dt = dt_days * 86400.0

    k1r = v
    k1v = acceleration(r, jd, bodies)

    k2r = v + 0.5 * dt * k1v
    k2v = acceleration(r + 0.5 * dt * k1r, jd + 0.5 * dt_days, bodies)

    k3r = v + 0.5 * dt * k2v
    k3v = acceleration(r + 0.5 * dt * k2r, jd + 0.5 * dt_days, bodies)

    k4r = v + dt * k3v
    k4v = acceleration(r + dt * k3r, jd + dt_days, bodies)

    r_new = r + dt * (k1r + 2*k2r + 2*k3r + k4r) / 6
    v_new = v + dt * (k1v + 2*k2v + 2*k3v + k4v) / 6

    return r_new, v_new


# 4. ВЫЧИСЛЕНИЕ МАТРИЦЫ ПЕРЕХОДА 
def compute_state_transition_matrix(r0, v0, start_jd, end_jd, dt_hours, bodies, 
                                   output_file="state_transition_matrix.csv"):
    """
    Вычисляет матрицу перехода состояния 6x6 (Φ(t)) для анализа чувствительности
    
    Полная матрица состояния Φ(t) размером 6×6:
    Φ(t) = [ Φ_rr  Φ_rv ]   [ ∂r/∂r₀  ∂r/∂v₀ ]
           [ Φ_vr  Φ_vv ] = [ ∂v/∂r₀  ∂v/∂v₀ ]
    
    Где:
    - Φ_rr = ∂r(t)/∂r₀ (3×3) - как положение зависит от начального положения
    - Φ_rv = ∂r(t)/∂v₀ (3×3) - как положение зависит от начальной скорости
    - Φ_vr = ∂v(t)/∂r₀ (3×3) - как скорость зависит от начального положения
    - Φ_vv = ∂v(t)/∂v₀ (3×3) - как скорость зависит от начальной скорости
    """
    print("ВЫЧИСЛЕНИЕ МАТРИЦЫ ПЕРЕХОДА СОСТОЯНИЯ")
    
    dt_days = dt_hours / 24.0
    
    # Маленькое возмущение для численного дифференцирования
    epsilon = 1e-6  # 1 мм в км
    
    # Создаем возмущенные начальные условия
    perturbations = []
    
    # Возмущения по положению (6 компонент: 3 для r, 3 для v)
    for i in range(3):
        # Возмущение по положению
        dr = np.zeros(3)
        dr[i] = epsilon
        perturbations.append(('position', i, dr, np.zeros(3)))
    
    # Возмущения по скорости
    for i in range(3):
        # Возмущение по скорости
        dv = np.zeros(3)
        dv[i] = epsilon
        perturbations.append(('velocity', i, np.zeros(3), dv))
    
    print(f"Вычисление матрицы перехода с {len(perturbations)} возмущениями...")
    print(f"Шаг интегрирования: {dt_hours} часа")
    print(f"Эпсилон для дифференцирования: {epsilon} км/км/с")
    
    # Интегрируем номинальную траекторию
    print("\n1. Интегрирование номинальной траектории...")
    r_nom = r0.copy()
    v_nom = v0.copy()
    jd = start_jd
    steps = int((end_jd - start_jd) / dt_days)
    
    # Сохраняем номинальные состояния
    nominal_states = []
    nominal_times = []
    
    for i in range(steps):
        if i % int(6/dt_hours) == 0:
            nominal_times.append(jd)
            nominal_states.append(np.concatenate([r_nom, v_nom]))
        
        r_nom, v_nom = rk4_step(r_nom, v_nom, jd, dt_days, bodies)
        jd += dt_days
    
    # Добавляем последнюю точку
    nominal_times.append(jd)
    nominal_states.append(np.concatenate([r_nom, v_nom]))
    
    nominal_states = np.array(nominal_states)  # (n, 6)
    nominal_times = np.array(nominal_times)
    
    # Интегрируем возмущенные траектории
    print(f"2. Интегрирование {len(perturbations)} возмущенных траекторий...")
    perturbed_states = []
    
    for pert_idx, (pert_type, coord_idx, dr, dv) in enumerate(perturbations):
        print(f"  Траектория {pert_idx+1}/{len(perturbations)}: {pert_type}[{coord_idx}]")
        
        r_pert = r0 + dr
        v_pert = v0 + dv
        jd = start_jd
        
        states = []
        
        for i in range(steps):
            if i % int(6/dt_hours) == 0:
                states.append(np.concatenate([r_pert, v_pert]))
            
            r_pert, v_pert = rk4_step(r_pert, v_pert, jd, dt_days, bodies)
            jd += dt_days
        
        # Добавляем последнюю точку
        states.append(np.concatenate([r_pert, v_pert]))
        perturbed_states.append(np.array(states))
    
    # Вычисляем матрицы перехода численным дифференцированием
    print("\n3. Вычисление матриц перехода...")
    
    # Матрицы состояния для каждого момента времени
    state_matrices = []  # Список матриц 6x6 для каждого момента времени
    
    for t_idx in range(len(nominal_times)):
        Phi = np.zeros((6, 6))
        
        # Для каждого возмущения вычисляем производную
        for pert_idx, (pert_type, coord_idx, dr, dv) in enumerate(perturbations):
            # Разность между возмущенным и номинальным состоянием
            delta_state = perturbed_states[pert_idx][t_idx] - nominal_states[t_idx]
            
            # Вычисляем производную (разностная схема)
            if pert_type == 'position':
                # Производная по начальному положению
                Phi[:, coord_idx] = delta_state / epsilon
            else:  # velocity
                # Производная по начальной скорости
                Phi[:, coord_idx + 3] = delta_state / epsilon
        
        state_matrices.append(Phi)
    
    state_matrices = np.array(state_matrices)  # (n, 6, 6)
    
    # Извлекаем отдельные блоки для сохранения
    Phi_rr_all = state_matrices[:, :3, :3]  # для всех времен
    Phi_vr_all = state_matrices[:, 3:, :3]  #  для всех времен
    
    # Полная матрица в конце
    final_state_matrix = state_matrices[-1]
    
    print(f"\n4. Сохранение результатов в {output_file}...")
    
    # Сохраняем результаты в CSV файл
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Записываем заголовок
        writer.writerow(["State Transition Matrix Data"])
        writer.writerow([f"Start JD: {start_jd}"])
        writer.writerow([f"End JD: {end_jd}"])
        writer.writerow([f"Epsilon: {epsilon}"])
        writer.writerow([f"Number of time points: {len(nominal_times)}"])
        writer.writerow([])
        
        # Записываем метаданные
        writer.writerow(["TIME_POINTS"])
        for t in nominal_times:
            writer.writerow([t])
        writer.writerow([])
        
        # Записываем номинальные состояния
        writer.writerow(["NOMINAL_STATES"])
        for i in range(len(nominal_times)):
            row = [nominal_times[i]] + list(nominal_states[i])
            writer.writerow(row)
        writer.writerow([])
        
        # Записываем матрицы состояния
        writer.writerow(["STATE_MATRICES"])
        writer.writerow(["time_index,row,col,value"])
        for t_idx in range(len(nominal_times)):
            for i in range(6):
                for j in range(6):
                    writer.writerow([t_idx, i, j, state_matrices[t_idx, i, j]])
        writer.writerow([])
        
        # Записываем финальную матрицу состояния
        writer.writerow(["FINAL_STATE_MATRIX"])
        writer.writerow(["row,col,value"])
        for i in range(6):
            for j in range(6):
                writer.writerow([i, j, final_state_matrix[i, j]])
        writer.writerow([])
        
        # Записываем Phi_rr_all
        writer.writerow(["PHI_RR_ALL"])
        writer.writerow(["time_index,i,j,value"])
        for t_idx in range(len(nominal_times)):
            for i in range(3):
                for j in range(3):
                    writer.writerow([t_idx, i, j, Phi_rr_all[t_idx, i, j]])
        writer.writerow([])
        
        # Записываем Phi_vr_all
        writer.writerow(["PHI_VR_ALL"])
        writer.writerow(["time_index,i,j,value"])
        for t_idx in range(len(nominal_times)):
            for i in range(3):
                for j in range(3):
                    writer.writerow([t_idx, i, j, Phi_vr_all[t_idx, i, j]])
    
    print(f"\nМатрица перехода успешно вычислена и сохранена в {output_file}!")
    print(f"  Размер state_matrices: {state_matrices.shape}")
    print(f"  Размер Phi_rr_all: {Phi_rr_all.shape}")
    print(f"  Размер Phi_vr_all: {Phi_vr_all.shape}")
    print(f"  Размер final_state_matrix: {final_state_matrix.shape}")
    
    # Пример как получить отдельные блоки
    Phi = final_state_matrix
    Phi_rr = Phi[:3, :3]  
    Phi_rv = Phi[:3, 3:]  
    Phi_vr = Phi[3:, :3]  
    Phi_vv = Phi[3:, 3:]  
    
    print(f"\nБлоки из final_state_matrix:")
    print(f"  Phi_rr (dr/dr0): {Phi_rr.shape}")
    print(f"  Phi_rv (dr/dv0): {Phi_rv.shape}")
    print(f"  Phi_vr (dv/dr0): {Phi_vr.shape}")
    print(f"  Phi_vv (dv/dv0): {Phi_vv.shape}")
    
    # Анализ матрицы
    print(f"\nАнализ матрицы перехода:")
    print(f"  Норма Phi_rr: {np.linalg.norm(Phi_rr):.6f}")
    print(f"  Норма Phi_rv: {np.linalg.norm(Phi_rv):.6f}")
    print(f"  Норма Phi_vr: {np.linalg.norm(Phi_vr):.6f}")
    print(f"  Норма Phi_vv: {np.linalg.norm(Phi_vv):.6f}")
    
    return {
        'state_matrices': state_matrices,
        'Phi_rr_all': Phi_rr_all,
        'Phi_vr_all': Phi_vr_all,
        'final_state_matrix': final_state_matrix,
        'times': nominal_times,
        'nominal_states': nominal_states
    }


# 5. ФУНКЦИЯ ДЛЯ РИСОВАНИЯ КРУГОВЫХ ОРБИТ
def plot_orbits_actual_coordinates(data, save_plot=True, show_plot=True):
    """Строит 3D график орбит и график разницы между расчетными и JPL данными"""
    
    if isinstance(data, str):
        data = np.load(data)
    
    traj_sc = data['sc_positions']      # наши посчитанные координаты
    traj_jpl = data['messenger_ephemeris']  # JPL координаты
    times = data['times']                # временные метки
    
    # Вычисляем разницу между расчетными и JPL данными
    pos_diff = np.linalg.norm(traj_sc - traj_jpl, axis=1)
    
    # Создаем фигуру с двумя subplots
    fig = plt.figure(figsize=(15, 6))
    
    # 1. 3D график орбит (без изменений)
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Строим наши посчитанные координаты (синяя линия)
    ax1.plot(traj_sc[:, 0], traj_sc[:, 1], traj_sc[:, 2], 
            'b-', linewidth=1.5, alpha=0.7, label='Наши расчеты')
    
    # Строим JPL координаты (красная линия)
    ax1.plot(traj_jpl[:, 0], traj_jpl[:, 1], traj_jpl[:, 2], 
            'r--', linewidth=1.5, alpha=0.7, label='JPL данные')
    
    # Начальные точки
    ax1.scatter(traj_sc[0, 0], traj_sc[0, 1], traj_sc[0, 2], 
               color='blue', s=30, marker='o', label='Начало (расчет)')
    ax1.scatter(traj_jpl[0, 0], traj_jpl[0, 1], traj_jpl[0, 2], 
               color='red', s=30, marker='s', label='Начало (JPL)')
    
    # Конечные точки
    ax1.scatter(traj_sc[-1, 0], traj_sc[-1, 1], traj_sc[-1, 2], 
               color='blue', s=30, marker='^', label='Конец (расчет)')
    ax1.scatter(traj_jpl[-1, 0], traj_jpl[-1, 1], traj_jpl[-1, 2], 
               color='red', s=30, marker='v', label='Конец (JPL)')
    
    ax1.set_xlabel('X (км)')
    ax1.set_ylabel('Y (км)')
    ax1.set_zlabel('Z (км)')
    ax1.set_title('Орбиты MESSENGER: наши расчеты vs JPL данные (SSB координаты)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. График разницы между расчетными и JPL данными (ТОЛЬКО ПЕРВЫЕ 3 СУТОК)
    ax2 = fig.add_subplot(122)
    
    # Преобразуем JD во время в днях от начала
    days_from_start = times - times[0]
    
    # Находим индекс, соответствующий 3 суткам (3 дня)
    mask_3days = days_from_start <= 3.0
    
    # Отфильтровываем данные для первых 3 суток
    days_3days = days_from_start[mask_3days]
    diff_3days = pos_diff[mask_3days]
    
    # Строим график только для 3 суток
    ax2.plot(days_3days, diff_3days, 'g-', linewidth=2, alpha=0.8)
    ax2.fill_between(days_3days, 0, diff_3days, alpha=0.3, color='green')
    
    # Добавляем горизонтальную линию для средней разницы за 3 суток
    mean_diff_3days = diff_3days.mean()
    ax2.axhline(y=mean_diff_3days, color='r', linestyle='--', alpha=0.7, 
                label=f'Средняя: {mean_diff_3days:.2f} км')
    
    # Находим и отмечаем максимальную разницу за 3 суток
    if len(diff_3days) > 0:
        max_diff_3days = diff_3days.max()
        max_idx_3days = np.argmax(diff_3days)
        ax2.scatter(days_3days[max_idx_3days], max_diff_3days, color='red', s=50, zorder=5)
        ax2.annotate(f'Макс: {max_diff_3days:.2f} км', 
                    xy=(days_3days[max_idx_3days], max_diff_3days),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax2.set_xlabel('Время от начала (дни)')
    ax2.set_ylabel('Разница позиций (км)')
    ax2.set_title('Разница между расчетными и JPL данными MESSENGER (первые 3 суток)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Добавляем вертикальную линию, показывающую границу 3 суток
    ax2.axvline(x=3.0, color='blue', linestyle=':', alpha=0.5, linewidth=1)
    ax2.text(3.05, ax2.get_ylim()[1]*0.95, '3 суток', rotation=90, 
             verticalalignment='top', fontsize=10, color='blue', alpha=0.7)
    
    plt.tight_layout()
    
    if save_plot:
        plt.savefig('orbits_comparison.png', dpi=150, bbox_inches='tight')
        print("\nСохранен график: orbits_comparison.png")
        print(f"  Средняя разница позиций за 3 суток: {mean_diff_3days:.2f} км")
        print(f"  Максимальная разница позиций за 3 суток: {max_diff_3days:.2f} км")
    
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    
    return traj_sc, traj_jpl, pos_diff


# 6. ЗАПУСК СИМУЛЯЦИИ
def save_messenger_orbit_file(times, positions, velocities, filename="messenger_orbit.txt"):
    """
    Сохраняет эфемериды MESSENGER в формате, аналогичном JPL
    """
    print(f"\nСохранение векторной таблицы MESSENGER в {filename}...")
    
    with open(filename, 'w') as f:
        # Заголовок
        f.write("JPL Vector Table for MESSENGER Spacecraft\n")
        f.write("=============================================\n")
        f.write("Reference frame: Solar System Barycenter (SSB)\n")
        f.write("Units: km, km/s\n")
        f.write(f"Start JD: {times[0]:.6f}\n")
        f.write(f"End JD: {times[-1]:.6f}\n")
        f.write(f"Number of points: {len(times)}\n")
        f.write("\n")
        f.write("JD, X, Y, Z, VX, VY, VZ\n")
        f.write("$$SOE\n")
        
        # Данные
        for i in range(len(times)):
            t = times[i]
            x, y, z = positions[i]
            vx, vy, vz = velocities[i]
            
            f.write(f"{t:.6f}, {x:.6f}, {y:.6f}, {z:.6f}, "
                   f"{vx:.12f}, {vy:.12f}, {vz:.12f}\n")
        
        f.write("$$EOE\n")
    
    print(f"  Сохранено {len(times)} точек")
    print(f"  Диапазон JD: {times[0]:.6f} – {times[-1]:.6f}")


def run_simulation(plot_results=True, save_plots=True, show_plots=True, 
                   start_jd=2457024.5, end_jd=2457028.5, dt_hours=0.002,
                   compute_state_matrix_separately=True,
                   spacecraft_file="messenger.txt"):
    """
    Запускает полную симуляцию движения MESSENGER"""
    print("Решение прямой задачи для космического аппарата")
    print(f"Файл с начальными положениями: {spacecraft_file}")
    print(f"Период: {start_jd:.1f} – {end_jd:.1f} JD")
    print(f"Шаг: {dt_hours} часа")

    dt_days = dt_hours / 24.0

    print("\n1. Загрузка векторных таблиц")
    base = "jpl_data"

    bodies = {}
    files = {
        "Sun":     (GM_SUN,     "sun.txt"),
        "Mercury": (GM_MERCURY, "mercury.txt"),
        "Venus":   (GM_VENUS,   "venus.txt"),
        "Earth":   (GM_EARTH,   "earth.txt"),
        "Jupiter": (GM_JUPITER, "jupiter.txt"),
        "Spacecraft": (0.0,     spacecraft_file)  # Изменено здесь
    }

    for name, (gm, fname) in files.items():
        try:
            pos, vel, t0, t1 = load_jpl_vector_table(os.path.join(base, fname), name)
            bodies[name] = (pos, vel, gm)
        except Exception as e:
            print(f"  Ошибка загрузки {fname}: {e}")
            if name != "Spacecraft":  # Изменено здесь
                raise e

    if "Spacecraft" not in bodies:  # Изменено здесь
        raise FileNotFoundError(f"Файл {spacecraft_file} не найден в директории jpl_data")
    
    print(f"\n2. Используем векторную таблицу космического аппарата из файла {spacecraft_file}")
    
    # интерполяторы для космического аппарата
    spacecraft_pos = bodies["Spacecraft"][0]  # Изменено здесь
    spacecraft_vel = bodies["Spacecraft"][1]  # Изменено здесь
    
    # начальные условия
    r = spacecraft_pos(start_jd) - bodies["Mercury"][0](start_jd)
    v = spacecraft_vel(start_jd) - bodies["Mercury"][1](start_jd)

    print("\n3. Интегрирование траектории")
    
    # интегрирование
    times        = []
    traj_sc     = []
    traj_sc_vel = []
    traj_mer    = []
    traj_earth  = []
    traj_spacecraft_eph = []  # Изменено здесь
    traj_spacecraft_eph_vel = []  # Изменено здесь

    dist_mercury = []
    dist_earth   = []
    dist_sun     = []

    jd = start_jd
    steps = int((end_jd - start_jd) / dt_days)

    for i in range(steps):
        if i % int(6/dt_hours) == 0:
            times.append(jd)

            r_mer = bodies["Mercury"][0](jd)
            v_mer = bodies["Mercury"][1](jd)
            
            # Координаты и скорость КА в SSB
            pos_sc = r + r_mer
            vel_sc = v + v_mer
            
            traj_sc.append(pos_sc.copy())
            traj_sc_vel.append(vel_sc.copy())
            
            # Позиции и скорости из космического аппарата для сравнения
            traj_spacecraft_eph.append(spacecraft_pos(jd).copy())  # Изменено здесь
            traj_spacecraft_eph_vel.append(spacecraft_vel(jd).copy())  # Изменено здесь

            mp = bodies["Mercury"][0](jd)
            ep = bodies["Earth"][0](jd)
            sp = bodies["Sun"][0](jd)

            r_sc = r + mp  # КА в SSB

            dist_mercury.append(np.linalg.norm(r_sc - mp))
            dist_earth.append(np.linalg.norm(r_sc - ep))
            dist_sun.append(np.linalg.norm(r_sc - sp))

            traj_mer.append(mp.copy())
            traj_earth.append(ep.copy())

        r, v = rk4_step(r, v, jd, dt_days, bodies)
        jd += dt_days

    # Преобразуем в массивы
    times_array = np.array(times)
    traj_sc_array = np.array(traj_sc)
    traj_sc_vel_array = np.array(traj_sc_vel)
    traj_spacecraft_eph_array = np.array(traj_spacecraft_eph)  # Изменено здесь
    traj_spacecraft_eph_vel_array = np.array(traj_spacecraft_eph_vel)  # Изменено здесь
    
    # анализ
    print("\n4. Анализ")

    dist_mercury = np.array(dist_mercury)  # Расстояние до Меркурия
    dist_earth   = np.array(dist_earth)    # Расстояние до Земли
    dist_sun     = np.array(dist_sun)      # Расстояние до Солнца

    # вычисляем разницу между интегрированной траекторией и данными из таблиц
    pos_diff = np.linalg.norm(traj_sc_array - traj_spacecraft_eph_array, axis=1)  # Изменено здесь
    
    print(f"  Сравнение с эфемеридами космического аппарата:")
    print(f"    Средняя разница позиций = {pos_diff.mean():.2f} км")
    print(f"    Максимальная разница позиций = {pos_diff.max():.2f} км")
    
    # Разница скоростей
    vel_diff = np.linalg.norm(traj_sc_vel_array - traj_spacecraft_eph_vel_array, axis=1)  # Изменено здесь
    print(f"    Средняя разница скоростей = {vel_diff.mean():.6f} км/с")
    print(f"    Максимальная разница скоростей = {vel_diff.max():.6f} км/с")
    
    print(f"\n  КА–Меркурий:")
    print(f"    min = {dist_mercury.min():.1f} км")
    print(f"    max = {dist_mercury.max():.1f} км")
    
    alts = dist_mercury - R_MERCURY
    print(f"  Высота над Меркурием:")
    print(f"    min = {alts.min():.1f} км")
    print(f"    max = {alts.max():.1f} км")

    print(f"\n  КА–Земля:")
    print(f"    min = {dist_earth.min()/1e6:.3f} млн км")
    print(f"    max = {dist_earth.max()/1e6:.3f} млн км")

    print(f"\n  КА–Солнце:")
    print(f"    min = {dist_sun.min()/1e6:.3f} млн км")
    print(f"    max = {dist_sun.max()/1e6:.3f} млн км")

    print("\n5. Сохранение результатов")

    # Сохраняем векторную таблицу
    save_messenger_orbit_file(
        times_array,
        traj_sc_array,
        traj_sc_vel_array,
        filename="spacecraft_orbit.txt"  # Изменено здесь
    )
    
    output_file = "direct_problem.npz"
    np.savez(
        output_file,
        times=times_array,
        sc_positions=traj_sc_array,
        sc_velocities=traj_sc_vel_array,
        messenger_ephemeris=traj_spacecraft_eph_array,  # Изменено здесь
        messenger_velocities=traj_spacecraft_eph_vel_array,  # Изменено здесь
        mercury_positions=np.array(traj_mer),
        earth_positions=np.array(traj_earth),
        dist_sc_mercury=dist_mercury,
        dist_sc_earth=dist_earth,
        dist_sc_sun=dist_sun,
        position_differences=pos_diff,
        velocity_differences=vel_diff,
        start_jd=start_jd,
        end_jd=end_jd,
        dt_hours=dt_hours,
        spacecraft_file=spacecraft_file  # Добавлено здесь
    )

    print(f"\nОбработка завершена. Файлы с результатами:")
    print(f"  - {output_file} (все данные в бинарном формате)")
    print(f"  - messenger_orbit.txt (векторная таблица в текстовом формате)")  # Изменено здесь
    
    # Вычисление матрицы перехода отдельно (если требуется)
    state_matrix_results = None
    if compute_state_matrix_separately:
        print("\n" + "="*60)
        print("НАЧИНАЕМ ВЫЧИСЛЕНИЕ МАТРИЦЫ ПЕРЕХОДА ОТДЕЛЬНО")
        print("="*60)
        
        # Используем начальные условия в системе Меркурия
        r0_state = spacecraft_pos(start_jd) - bodies["Mercury"][0](start_jd)  # Изменено здесь
        v0_state = spacecraft_vel(start_jd) - bodies["Mercury"][1](start_jd)  # Изменено здесь
        
        state_matrix_results = compute_state_transition_matrix(
            r0=r0_state,
            v0=v0_state,
            start_jd=start_jd,
            end_jd=end_jd,
            dt_hours=dt_hours,
            bodies=bodies,
            output_file="state_transition_matrix.csv"
        )
    
    # Визуализация круговых орбит (если включено)
    if plot_results:
        plot_orbits_actual_coordinates(output_file, save_plot=save_plots, show_plot=show_plots)
    
    # Возвращаем результаты
    results = {
        'times': times_array,
        'sc_positions': traj_sc_array,
        'sc_velocities': traj_sc_vel_array,
        'spacecraft_ephemeris': traj_spacecraft_eph_array,  # Изменено здесь
        'spacecraft_velocities': traj_spacecraft_eph_vel_array,  # Изменено здесь
        'mercury_positions': np.array(traj_mer),
        'earth_positions': np.array(traj_earth),
        'dist_sc_mercury': dist_mercury,
        'dist_sc_earth': dist_earth,
        'dist_sc_sun': dist_sun,
        'position_differences': pos_diff,
        'velocity_differences': vel_diff,
        'start_jd': start_jd,
        'end_jd': end_jd,
        'dt_hours': dt_hours,
        'spacecraft_file': spacecraft_file,  # Добавлено здесь
        'output_file': output_file
    }
    
    if state_matrix_results is not None:
        results['state_matrix'] = state_matrix_results
    
    return results


def test_messenger_orbit_file():
    """Тестирование загрузки сохраненного файла"""
    print("\nТестирование загрузки сохраненного файла messenger_orbit.txt...")
    
    try:
        pos_i, vel_i, t0, t1 = load_jpl_vector_table("messenger_orbit.txt", "Spacecraft (наши расчеты)")
        print(f"Успешно загружено! Диапазон JD: {t0:.6f} – {t1:.6f}")
        
        # Проверяем интерполяцию
        test_jd = (t0 + t1) / 2
        pos = pos_i(test_jd)
        vel = vel_i(test_jd)
        print(f"Позиция на JD {test_jd:.6f}:")
        print(f"  X = {pos[0]:.6f} км")
        print(f"  Y = {pos[1]:.6f} км")
        print(f"  Z = {pos[2]:.6f} км")
        print(f"Скорость на JD {test_jd:.6f}:")
        print(f"  VX = {vel[0]:.12f} км/с")
        print(f"  VY = {vel[1]:.12f} км/с")
        print(f"  VZ = {vel[2]:.12f} км/с")
        
    except Exception as e:
        print(f"Ошибка загрузки: {e}")


# Сохраняем старую функцию для обратной совместимости
def solve_direct_problem():
    """Алиас для обратной совместимости"""
    return run_simulation()


if __name__ == "__main__":
    # Запуск с параметрами по умолчанию
    results = run_simulation(compute_state_matrix_separately=True)
    test_messenger_orbit_file()
    
    # Пример как использовать матрицы состояния из результатов
    if 'state_matrix' in results:
        print("ИНФОРМАЦИЯ О МАТРИЦЕ ПЕРЕХОДА:")
        
        state_matrix_data = results['state_matrix']
        
        # Пример как получить отдельные блоки
        if 'final_state_matrix' in state_matrix_data:
            Phi = state_matrix_data['final_state_matrix']
            
            # Извлекаем отдельные блоки
            Phi_rr = Phi[:3, :3]  
            Phi_rv = Phi[:3, 3:]  
            Phi_vr = Phi[3:, :3]  
            Phi_vv = Phi[3:, 3:]  
            
            print(f"\nPhi_rr = dr/dr0")
            print(Phi_rr)
            
            print(f"\nPhi_rv = dr/dv0")
            print(Phi_rv)
            
            print(f"\nPhi_vr = dv/dr0")
            print(Phi_vr)
            
            print(f"\nPhi_vv = dv/dv0")
            print(Phi_vv)