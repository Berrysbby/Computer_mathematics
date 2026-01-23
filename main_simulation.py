import numpy as np
from scipy.interpolate import interp1d
import os
import matplotlib.pyplot as plt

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
    print(f"  Диапазон JD: {times[0]:.6f} – {times[-1]:.6f}")
    print(f"  Длительность: {(times[-1] - times[0]):.6f} дней = {(times[-1] - times[0])*24:.2f} часов")
    print(f"  Шаг: {((times[-1] - times[0])/(len(times)-1)*24*60):.1f} минут")

    pos_i = interp1d(times, pos, axis=0, bounds_error=False, fill_value="extrapolate")
    vel_i = interp1d(times, vel, axis=0, bounds_error=False, fill_value="extrapolate")

    return pos_i, vel_i, times[0], times[-1]

# 3. ДИНАМИКА
def acceleration(r_sc_ssb, jd, bodies):
    """Все вычисления в SSB"""
    a = np.zeros(3)
    
    for name, (pos_i, _, gm) in bodies.items():
        if name == "Messenger":
            continue
            
        r_body = pos_i(jd)
        dr = r_sc_ssb - r_body  # Вектор ОТ тела К КА
        d = np.linalg.norm(dr)
        if d > 1e-6:
            a += -gm * dr / d**3
    return a

def rk4_step(r, v, jd, dt_days, bodies):
    """Шаг RK4 для координат в SSB"""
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

# 4. ЗАПУСК
def solve_direct_problem():
    print("Решение прямой задачи для MESSENGER")
    print("=" * 60)

    print("\n1. Загрузка векторных таблиц")
    print("-" * 60)
    
    base = "jpl_data"
    bodies = {}
    
    files = {
        "Sun":     (GM_SUN,     "sun.txt"),
        "Mercury": (GM_MERCURY, "mercury.txt"),
        "Venus":   (GM_VENUS,   "venus.txt"),
        "Earth":   (GM_EARTH,   "earth.txt"),
        "Mars":    (GM_SUN * 3.227e-7, "mars.txt"),     # ДОБАВИТЬ!
        "Jupiter": (GM_JUPITER, "jupiter.txt"),
        "Saturn":  (GM_SUN * 2.858e-4, "saturn.txt"),   # ДОБАВИТЬ!
        "Messenger": (0.0,      "messenger.txt")
    }

    for name, (gm, fname) in files.items():
        try:
            pos, vel, t0, t1 = load_jpl_vector_table(os.path.join(base, fname), name)
            bodies[name] = (pos, vel, gm)
            
            # Для Messenger запоминаем диапазон данных
            if name == "Messenger":
                messenger_start = t0
                messenger_end = t1
                messenger_duration = t1 - t0
                
        except Exception as e:
            print(f"  Ошибка загрузки {fname}: {e}")
            if name != "Messenger":
                raise e

    if "Messenger" not in bodies:
        raise FileNotFoundError("Файл messenger.txt не найден в директории jpl_data")
    
    # Используем тот же временной диапазон, что и в JPL данных
    start_jd = messenger_start
    end_jd = messenger_end
    dt_hours = 0.25/60.0 
    dt_days = dt_hours / 24.0
    
    print(f"\n2. Параметры интегрирования (используем диапазон JPL данных)")
    print("-" * 60)
    print(f"  Начало: JD {start_jd:.6f}")
    print(f"  Конец:  JD {end_jd:.6f}")
    print(f"  Длительность: {messenger_duration:.6f} дней = {messenger_duration*24:.2f} часов")
    print(f"  Шаг интегрирования: {dt_hours:.6f} часа = {dt_hours*60:.0f} минут")
    
    # Расчет количества шагов
    steps = int(messenger_duration / dt_days)
    print(f"  Количество шагов: {steps:,}")
    
    print("\n3. Начальные условия")
    print("-" * 60)
    
    # Получаем начальные условия из JPL данных Messenger
    r_sc_ssb = bodies["Messenger"][0](start_jd)  # Положение КА в SSB
    v_sc_ssb = bodies["Messenger"][1](start_jd)  # Скорость КА в SSB
    
    # Проверка начальных условий
    r_mer_start = bodies["Mercury"][0](start_jd)
    dist_to_mer_start = np.linalg.norm(r_sc_ssb - r_mer_start)
    
    print(f"  Начальное положение КА в SSB: [{r_sc_ssb[0]:.2e}, {r_sc_ssb[1]:.2e}, {r_sc_ssb[2]:.2e}] км")
    print(f"  Начальная скорость КА в SSB: [{v_sc_ssb[0]:.2f}, {v_sc_ssb[1]:.2f}, {v_sc_ssb[2]:.2f}] км/с")
    print(f"  Расстояние до Меркурия в начале: {dist_to_mer_start:.1f} км")
    print(f"  Высота над Меркурием: {dist_to_mer_start - R_MERCURY:.1f} км")
    
    print("\n4. Интегрирование")
    print("-" * 60)
    
    # Массивы для результатов
    times = []                # JD
    traj_sc = []              # наши расчеты позиций (SSB)
    traj_sc_vel = []          # наши расчеты скоростей (SSB)
    traj_jpl = []             # JPL позиции (SSB)
    traj_jpl_vel = []         # JPL скорости (SSB)
    dist_mercury = []         # расстояния до Меркурия
    
    jd = start_jd
    save_interval = 4  # сохраняем каждый шаг (каждую минуту)
    
    print(f"  Сохраняем данные каждый {save_interval} шагов (каждую минуту)")
    print(f"  Ожидаемое количество точек: {steps}")
    
    for i in range(steps):
        # Сохраняем каждый шаг
        if i % save_interval == 0:
            times.append(jd)
            
            # Наши расчетные значения
            traj_sc.append(r_sc_ssb.copy())
            traj_sc_vel.append(v_sc_ssb.copy())
            
            # JPL значения для сравнения
            traj_jpl.append(bodies["Messenger"][0](jd).copy())
            traj_jpl_vel.append(bodies["Messenger"][1](jd).copy())
            
            # Расстояние до Меркурия
            r_mer = bodies["Mercury"][0](jd)
            dist_mercury.append(np.linalg.norm(r_sc_ssb - r_mer))
        
        # Шаг интегрирования
        r_sc_ssb, v_sc_ssb = rk4_step(r_sc_ssb, v_sc_ssb, jd, dt_days, bodies)
        jd += dt_days
        
        # Прогресс
        if i % (steps//10) == 0 and i > 0:
            progress = i / steps * 100
            elapsed_days = (jd - start_jd)
            print(f"  Прогресс: {progress:.0f}% (прошло {elapsed_days*24:.1f} часов)")
    
    print(f"  Интегрирование завершено!")
    print(f"  Фактическое время конца: JD {jd:.6f}")
    print(f"  Получено {len(times)} точек")
    
    print("\n5. Анализ результатов")
    print("-" * 60)
    
    # Преобразуем в numpy массивы
    times_array = np.array(times)
    traj_sc_array = np.array(traj_sc)
    traj_sc_vel_array = np.array(traj_sc_vel)
    traj_jpl_array = np.array(traj_jpl)
    traj_jpl_vel_array = np.array(traj_jpl_vel)
    dist_mercury_array = np.array(dist_mercury)
    
    # Вычисляем разницы
    pos_diff = np.linalg.norm(traj_sc_array - traj_jpl_array, axis=1)
    vel_diff = np.linalg.norm(traj_sc_vel_array - traj_jpl_vel_array, axis=1)
    
    print(f"  Сравнение с эфемеридами Messenger:")
    print(f"    Средняя разница позиций = {pos_diff.mean():.6f} км")
    print(f"    Максимальная разница позиций = {pos_diff.max():.6f} км")
    print(f"    Средняя разница скоростей = {vel_diff.mean():.6f} км/с")
    print(f"    Максимальная разница скоростей = {vel_diff.max():.6f} км/с")
    print(f"    Разница позиций в конце = {pos_diff[-1]:.6f} км")
    
    # Оценка точности
    if pos_diff.mean() < 1.0:
        accuracy = "✓ Отличная точность!"
    elif pos_diff.mean() < 10.0:
        accuracy = "✓ Хорошая точность"
    elif pos_diff.mean() < 100.0:
        accuracy = "⚠ Приемлемая точность"
    else:
        accuracy = "✗ Плохая точность!"
    print(f"    {accuracy}")
    
    print(f"\n  КА–Меркурий:")
    print(f"    min = {dist_mercury_array.min():.1f} км")
    print(f"    max = {dist_mercury_array.max():.1f} км")
    print(f"    Высота min = {dist_mercury_array.min() - R_MERCURY:.1f} км")
    print(f"    Высота max = {dist_mercury_array.max() - R_MERCURY:.1f} км")
    
    # Анализ периодичности (орбитальный период Меркурия ~8 часов)
    if len(dist_mercury_array) > 2:
        from scipy.signal import find_peaks
        inv_dist = 1.0 / dist_mercury_array
        peaks, _ = find_peaks(inv_dist, height=0.9*np.max(inv_dist), distance=100)
        if len(peaks) >= 2:
            for i in range(min(len(peaks)-1, 3)):
                period_hours = (times_array[peaks[i+1]] - times_array[peaks[i]]) * 24
                print(f"    Период обращения {i+1}: {period_hours:.1f} часов")
    
    print("\n6. Сохранение результатов")
    print("-" * 60)
    
    # Сохранение в NPZ
    output_file = "direct_problem.npz"
    np.savez(
        output_file,
        times=times_array,
        sc_positions=traj_sc_array,
        sc_velocities=traj_sc_vel_array,
        messenger_ephemeris=traj_jpl_array,
        messenger_ephemeris_vel=traj_jpl_vel_array,
        dist_sc_mercury=dist_mercury_array,
        position_differences=pos_diff,
        velocity_differences=vel_diff,
        start_jd=start_jd,
        end_jd=end_jd,
        dt_hours=dt_hours
    )
    
    print(f"  Файл с результатами: {output_file}")
    print(f"  Сохранено {len(times)} точек (каждую минуту)")
    
    # Сохранение в текстовый файл с позицией и скоростью
    print("\n7. Сохранение векторной таблицы")
    print("-" * 60)
    
    filename = "messenger_orbit.txt"
    print(f"Создаем файл: {filename}")

    with open(filename, 'w', encoding='utf-8') as f:
        # Заголовок
        f.write("# Векторная таблица MESSENGER - расчетная орбита\n")
        f.write("# Время(JD) X(км) Y(км) Z(км) VX(км/с) VY(км/с) VZ(км/с) ошибка_позиции(км)\n")
    
        # Данные
        for i in range(len(times_array)):
            f.write(f"{times_array[i]:.9f} "
                   f"{traj_sc_array[i,0]:.6f} {traj_sc_array[i,1]:.6f} {traj_sc_array[i,2]:.6f} "
                   f"{traj_sc_vel_array[i,0]:.6f} {traj_sc_vel_array[i,1]:.6f} {traj_sc_vel_array[i,2]:.6f} "
                   f"{pos_diff[i]:.6f}\n")

    print(f"  Сохранено {len(times_array)} точек с позицией и скоростью")
    print(f"  Файл охватывает {messenger_duration:.2f} дней")
    
    # Визуализация
    print("\n8. Визуализация")
    print("-" * 60)
    
    # Создаем временную структуру данных для функции plot_orbits_actual_coordinates
    class SimpleData:
        def __init__(self, times, sc_pos, jpl_pos, pos_diff):
            self.times = times
            self.sc_positions = sc_pos
            self.messenger_ephemeris = jpl_pos
            self.position_differences = pos_diff
    
    # Вызываем функцию визуализации
    data_dict = {
        'times': times_array,
        'sc_positions': traj_sc_array,
        'messenger_ephemeris': traj_jpl_array,
        'position_differences': pos_diff
    }
    
    # Сохраняем временные данные
    temp_file = "temp_plot_data.npz"
    np.savez(temp_file, **data_dict)
    
    # Функция для построения графиков (упрощенная версия)
    def plot_results_simple(times, sc_pos, jpl_pos, pos_diff):
        """Упрощенная визуализация результатов"""
        hours_from_start = (times - times[0]) * 24
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 1. 3D траектория
        ax1 = axes[0]
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.plot(sc_pos[:, 0], sc_pos[:, 1], sc_pos[:, 2], 'b-', alpha=0.7, label='Наши расчеты')
        ax1.plot(jpl_pos[:, 0], jpl_pos[:, 1], jpl_pos[:, 2], 'r--', alpha=0.7, label='JPL данные')
        ax1.set_xlabel('X (км)')
        ax1.set_ylabel('Y (км)')
        ax1.set_zlabel('Z (км)')
        ax1.set_title('Орбита MESSENGER (2 дня)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Разница позиций
        ax2 = axes[1]
        ax2.plot(hours_from_start, pos_diff, 'g-', linewidth=2)
        ax2.fill_between(hours_from_start, 0, pos_diff, alpha=0.3, color='green')
        ax2.axhline(y=pos_diff.mean(), color='r', linestyle='--', 
                   label=f'Средняя: {pos_diff.mean():.2f} км')
        ax2.set_xlabel('Время от начала (часы)')
        ax2.set_ylabel('Разница позиций (км)')
        ax2.set_title('Ошибка интегрирования')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Расстояние до Меркурия
        ax3 = axes[2]
        dist_mer = np.linalg.norm(sc_pos - traj_jpl_array, axis=1)
        ax3.plot(hours_from_start, dist_mercury_array/1000, 'b-', linewidth=2)
        ax3.set_xlabel('Время от начала (часы)')
        ax3.set_ylabel('Расстояние до Меркурия (тыс. км)')
        ax3.set_title('КА–Меркурий расстояние')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('integration_results.png', dpi=150, bbox_inches='tight')
        print("  Сохранен график: integration_results.png")
        plt.show()
    
    # Запускаем визуализацию
    plot_results_simple(times_array, traj_sc_array, traj_jpl_array, pos_diff)
    
    # Удаляем временный файл
    if os.path.exists(temp_file):
        os.remove(temp_file)
    
    print("\n" + "="*60)
    print("РАСЧЕТ ЗАВЕРШЕН")
    print("="*60)
    print(f"Временной диапазон: {start_jd:.6f} - {end_jd:.6f} JD")
    print(f"Длительность: {messenger_duration:.4f} дней = {messenger_duration*24:.1f} часов")
    print(f"Количество точек: {len(times_array)}")
    print(f"Средняя ошибка: {pos_diff.mean():.2f} км")
    
    return True

if __name__ == "__main__":
    solve_direct_problem()