import numpy as np
import sympy as sp
import os
import matplotlib.pyplot as plt
import csv
import math
from functools import lru_cache
import spiceypy as spice

# 1. КОНСТАНТЫ

AU_KM = 1.495978707e8              # км в одной астрономической единице
SECONDS_PER_DAY = 86400.0

# Гравитационные параметры в AU^3/day^2
GM_SUN_KM = 1.3271244004193938e11  # км^3/с^2
GM_CONVERSION = SECONDS_PER_DAY**2 / AU_KM**3
GM_SUN     = GM_SUN_KM * GM_CONVERSION
GM_MERCURY = GM_SUN * 1.6601e-7
GM_EARTH   = GM_SUN * 3.0034896e-6
GM_VENUS   = GM_SUN * 2.4478383e-6
GM_JUPITER = GM_SUN * 9.547919e-4
C_AU_DAY = 299792.458 * SECONDS_PER_DAY / AU_KM  # скорость света, AU/day

R_MERCURY = 2439.7 / AU_KM          # радиус Меркурия, AU


# 2. ЗАГРУЗКА ЭФЕМЕРИД SPICE (SSB)

SPICE_KERNELS_LOADED = False
SPICE_NEIGHBOUR_WARNINGS = set()
SPICE_KERNEL_DIR = os.path.dirname(os.path.abspath(__file__))
SPICE_KERNEL_FILES = ("de442t.bsp", "msgr_final.bsp")


def load_spice_kernels():
    """Загружает планетную и MESSENGER-эфемериды из BSP-файлов."""
    global SPICE_KERNELS_LOADED

    if SPICE_KERNELS_LOADED:
        return

    for kernel_name in SPICE_KERNEL_FILES:
        kernel_path = os.path.join(SPICE_KERNEL_DIR, kernel_name)
        if not os.path.isfile(kernel_path):
            raise FileNotFoundError(
                f"Не найден SPICE-файл {kernel_name}. "
                f"Ожидаемый путь: {kernel_path}"
            )
        spice.furnsh(kernel_path)
        print(f"Загружена SPICE-эфемерида: {kernel_path}")

    SPICE_KERNELS_LOADED = True


def jd_to_et(jd):
    """Переводит юлианскую дату JD (TDB) в секунды ET после J2000."""
    return (float(jd) - 2451545.0) * SECONDS_PER_DAY


@lru_cache(maxsize=200000)
def _spice_state_cached(target, jd):
    """Получает барицентрическое состояние объекта относительно SSB."""
    et = jd_to_et(jd)
    state, _light_time = spice.spkezr(
        str(target), et, "J2000", "NONE", "0"
    )
    return np.asarray(state, dtype=float)


def get_spice_state(target, jd, find_neighbour=False):
    """
    Возвращает состояние объекта в SSB.

    SPICE возвращает км и км/с. Программа использует AU и AU/day,
    поэтому преобразование выполняется здесь.

    Для MESSENGER при отсутствии эфемериды выполняется поиск ближайшей
    доступной даты по обе стороны от запрошенного момента.
    """
    jd = float(jd)

    try:
        state = _spice_state_cached(str(target), jd)
        used_jd = jd
    except Exception as original_error:
        if not find_neighbour:
            raise RuntimeError(
                f"SPICE не смог получить состояние объекта {target} "
                f"на JD {jd:.8f}: {original_error}"
            ) from original_error

        # Сначала проверяются близкие моменты, затем более удалённые.
        # Это позволяет перейти к соседнему участку разрывной эфемериды.
        offsets_seconds = (
            1, 10, 60, 300, 900, 1800, 3600,
            7200, 21600, 43200, 86400, 172800, 259200
        )
        state = None
        used_jd = None
        neighbour_error = None

        for offset in offsets_seconds:
            for direction in (-1.0, 1.0):
                candidate_jd = jd + direction * offset / SECONDS_PER_DAY
                try:
                    state = _spice_state_cached(str(target), candidate_jd)
                    used_jd = candidate_jd
                    break
                except Exception as error:
                    neighbour_error = error
            if state is not None:
                break

        if state is None:
            raise RuntimeError(
                f"Для MESSENGER не удалось найти доступное состояние "
                f"в пределах 3 суток от JD {jd:.8f}. "
                f"Исходная ошибка: {original_error}. "
                f"Последняя ошибка: {neighbour_error}"
            ) from original_error

        warning_key = (round(jd, 10), round(used_jd, 10))
        if warning_key not in SPICE_NEIGHBOUR_WARNINGS:
            print(
                f"  ВНИМАНИЕ: для MESSENGER нет состояния на JD {jd:.8f}; "
                f"использована ближайшая доступная дата JD {used_jd:.8f}"
            )
            SPICE_NEIGHBOUR_WARNINGS.add(warning_key)

    position_au = state[:3] / AU_KM
    velocity_au_day = state[3:] * SECONDS_PER_DAY / AU_KM
    return position_au, velocity_au_day, used_jd


def make_spice_interpolators(target, find_neighbour=False):
    """
    Создаёт функции положения и скорости с тем же интерфейсом,
    который использовался ранее для табличных JPL-интерполяторов.
    """
    def position(jd):
        pos, _vel, _used_jd = get_spice_state(
            target, jd, find_neighbour=find_neighbour
        )
        return pos

    def velocity(jd):
        _pos, vel, _used_jd = get_spice_state(
            target, jd, find_neighbour=find_neighbour
        )
        return vel

    return position, velocity


# Постоянный кэш планетных эфемерид. Планеты меняют положение плавно,
# поэтому для интегрирования используем кубическую интерполяцию Эрмита
# по положениям и скоростям SPICE с узлом через каждую минуту.
PLANETARY_CACHE_FILE = os.path.join(SPICE_KERNEL_DIR, "planetary_ephemeris_cache.npz")
PLANETARY_CACHE_STEP_SECONDS = 60.0
PLANETARY_NAIF_IDS = {
    "Sun": "10",
    "Mercury": "199",
    "Venus": "299",
    "Earth": "399",
    "Jupiter": "5",
}

def _kernel_signature():
    signature = []
    for name in SPICE_KERNEL_FILES:
        path = os.path.join(SPICE_KERNEL_DIR, name)
        stat = os.stat(path)
        signature.append((name, int(stat.st_size), int(stat.st_mtime_ns)))
    return signature


def prepare_planetary_ephemeris_cache(start_jd, end_jd, force_rebuild=False):
    """Загружает либо строит минутный кэш планетных состояний в AU и AU/day."""

    start_jd = float(start_jd)
    end_jd = float(end_jd)

    step_seconds = PLANETARY_CACHE_STEP_SECONDS
    step_days = step_seconds / SECONDS_PER_DAY

    signature = _kernel_signature()

    if end_jd <= start_jd:
        raise ValueError("Конечная дата должна быть больше начальной")

    if os.path.isfile(PLANETARY_CACHE_FILE) and not force_rebuild:
        try:
            with np.load(PLANETARY_CACHE_FILE, allow_pickle=False) as cache:

                times = cache["times"].copy()

                valid = (
                    float(cache["start_jd"]) == start_jd
                    and float(cache["end_jd"]) == end_jd
                    and float(cache["step_seconds"]) == step_seconds
                    and str(cache["kernel_signature"].item()) == repr(signature)
                    and tuple(cache["names"].tolist()) == tuple(PLANETARY_NAIF_IDS)
                    and len(times) >= 2
                    and np.all(np.isfinite(times))
                    and np.all(np.diff(times) > 0.0)
                    and times[0] == start_jd
                    and times[-1] == end_jd
                )

                if valid:
                    positions = cache["positions"].copy()
                    velocities = cache["velocities"].copy()

                    print(
                        f"Планетные эфемериды загружены из кэша: "
                        f"{PLANETARY_CACHE_FILE}"
                    )

                    return _make_cached_planet_bodies(
                        times, positions, velocities
                    )

                print(
                    "Кэш содержит некорректную временную сетку. "
                    "Будет создан заново."
                )

        except Exception as error:
            print(
                f"Кэш эфемерид не удалось прочитать ({error}); "
                "будет создан заново."
            )

    print("Создание кэша планетных эфемерид SPICE (шаг 60 секунд)...")

    duration_seconds = (end_jd - start_jd) * SECONDS_PER_DAY

    full_steps = int(np.floor(duration_seconds / step_seconds))

    # Основная сетка с целым числом минутных интервалов.
    times = (
        start_jd
        + np.arange(full_steps + 1, dtype=float) * step_days
    )

    # Убираем возможные проблемы округления последнего узла.
    times = times[times < end_jd]

    # Конечная точка добавляется ровно один раз.
    times = np.append(times, end_jd)

    # Контроль временной сетки.
    differences = np.diff(times)

    if (
        len(times) < 2
        or not np.all(np.isfinite(times))
        or np.any(differences <= 0.0)
    ):
        raise RuntimeError(
            "Не удалось построить строго возрастающую сетку "
            "планетных эфемерид."
        )

    names = tuple(PLANETARY_NAIF_IDS)

    positions = np.empty((len(names), len(times), 3), dtype=float)
    velocities = np.empty_like(positions)

    for body_index, name in enumerate(names):
        target = PLANETARY_NAIF_IDS[name]

        print(f"  Кэширование {name}: {len(times)} временных узлов")

        for time_index, jd in enumerate(times):
            pos, vel, _ = get_spice_state(target, jd)

            positions[body_index, time_index] = pos
            velocities[body_index, time_index] = vel

    np.savez_compressed(
        PLANETARY_CACHE_FILE,
        start_jd=np.array(start_jd),
        end_jd=np.array(end_jd),
        step_seconds=np.array(step_seconds),
        kernel_signature=np.array(repr(signature)),
        names=np.array(names),
        times=times,
        positions=positions,
        velocities=velocities,
    )

    print(f"Кэш эфемерид сохранён: {PLANETARY_CACHE_FILE}")

    return _make_cached_planet_bodies(
        times, positions, velocities
    )

def _make_cached_planet_bodies(times, positions, velocities):
    """Создаёт функции состояния с кубической интерполяцией Эрмита."""
    names = tuple(PLANETARY_NAIF_IDS)
    bodies = {}
    # Отдельная неизменяемая временная сетка для поиска интервала.
    # bisect_right не вызывает нативный np.searchsorted, на котором
    # в Windows-процессе возникал access violation.
    times_for_search = tuple(float(value) for value in times)
    for body_index, name in enumerate(names):
        p = positions[body_index]
        v = velocities[body_index]

        def state_at(jd, p=p, v=v, times=times, search_times=times_for_search):
            from bisect import bisect_right

            jd = float(jd)
            if jd < search_times[0] - 1e-12 or jd > search_times[-1] + 1e-12:
                raise ValueError(f"JD {jd:.10f} вне диапазона кэша планетных эфемерид")
            i = bisect_right(search_times, jd) - 1
            i = max(0, min(i, len(search_times) - 2))
            h = times[i + 1] - times[i]

            if not np.isfinite(h) or h <= 0.0:
                raise ValueError(
                    f"Некорректный интервал интерполяции: "
                    f"times[{i}]={times[i]:.15f}, "
                    f"times[{i + 1}]={times[i + 1]:.15f}, "
                    f"h={h}"
                )

            u = min(1.0, max(0.0, (jd - times[i]) / h))
            u2, u3 = u * u, u * u * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            position = (h00 * p[i] + h10 * h * v[i]
                        + h01 * p[i + 1] + h11 * h * v[i + 1])
            dh00 = (6.0 * u2 - 6.0 * u) / h
            dh10 = 3.0 * u2 - 4.0 * u + 1.0
            dh01 = (-6.0 * u2 + 6.0 * u) / h
            dh11 = 3.0 * u2 - 2.0 * u
            velocity = (dh00 * p[i] + dh10 * v[i]
                        + dh01 * p[i + 1] + dh11 * v[i + 1])
            return position, velocity

        bodies[name] = (
            lambda jd, fn=state_at: fn(jd)[0],
            lambda jd, fn=state_at: fn(jd)[1],
        )
    return bodies


def validate_planetary_ephemeris_cache(cached_bodies, start_jd, end_jd, sample_count=9):
    """Контроль интерполяции: сравнивает её с прямыми запросами SPICE."""
    test_times = np.linspace(
        start_jd + 0.173 * (end_jd - start_jd),
        end_jd - 0.173 * (end_jd - start_jd),
        sample_count
    )
    max_position_error_km = 0.0
    max_velocity_error_mm_s = 0.0
    for name, target in PLANETARY_NAIF_IDS.items():
        position_func, velocity_func = cached_bodies[name]
        for jd in test_times:
            exact_pos, exact_vel, _ = get_spice_state(target, jd)
            interp_pos = position_func(jd)
            interp_vel = velocity_func(jd)
            max_position_error_km = max(
                max_position_error_km,
                float(np.linalg.norm(interp_pos - exact_pos) * AU_KM)
            )
            velocity_error_mm_s = (
                np.linalg.norm(interp_vel - exact_vel) * AU_KM / SECONDS_PER_DAY * 1000.0
            )
            max_velocity_error_mm_s = max(
                max_velocity_error_mm_s, float(velocity_error_mm_s)
            )
    print("Проверка интерполяции кэша по прямым запросам SPICE:")
    print(f"  Максимальная ошибка положения: {max_position_error_km:.6e} км")
    print(f"  Максимальная ошибка скорости: {max_velocity_error_mm_s:.6e} мм/с")


# 3. БАРИЦЕНТРИЧЕСКАЯ ДИНАМИКА: УРАВНЕНИЯ ЭЙНШТЕЙНА — ИНФЕЛЬДА — ХОФФМАНА (1PN)

# В уравнениях ЭИХ используются барицентрические координаты и скорости.
# Список тел с ненулевыми гравитационными параметрами формируется из bodies;
# Spacecraft/Messenger рассматривается как пробное тело с пренебрежимо малой массой.

def _safe_vector_norm3(vector, context):
    """Безопасная норма 3D-вектора с диагностикой некорректных значений."""

    values = np.asarray(vector, dtype=np.float64)

    if values.shape != (3,):
        raise ValueError(
            f"Некорректный 3D-вектор ({context}): "
            f"shape={values.shape}, value={values!r}"
        )

    x = float(values[0])
    y = float(values[1])
    z = float(values[2])

    if not (
        math.isfinite(x)
        and math.isfinite(y)
        and math.isfinite(z)
    ):
        raise FloatingPointError(
            f"Неконечные координаты при вычислении расстояния ({context}): "
            f"vector=({x}, {y}, {z})"
        )

    return math.hypot(x, y, z)


def _validate_eih_state(x_a, v_a, jd, body_a_name):
    """Проверяет состояние тела перед вычислением ЭИХ-ускорения."""
    for label, vector in (("position", x_a), ("velocity", v_a)):
        values = np.asarray(vector, dtype=float)
        if values.shape != (3,) or not all(
            math.isfinite(float(value)) for value in values
        ):
            raise FloatingPointError(
                f"Некорректное состояние тела {body_a_name or 'MESSENGER'} "
                f"на JD {jd:.12f}: {label}={values!r}, shape={values.shape}"
            )


def _massive_body_states(jd, bodies):
    """Возвращает барицентрические состояния и GM всех массивных тел."""
    states = {}
    for name, (pos_i, vel_i, gm) in bodies.items():
        if name.lower() in ("spacecraft", "messenger") or gm <= 0.0:
            continue
        # Копии гарантируют, что вычисления EIH не работают с массивами,
        # принадлежащими интерполятору/кэшу эфемерид.
        position = np.array(pos_i(jd), dtype=np.float64, copy=True)
        velocity = np.array(vel_i(jd), dtype=np.float64, copy=True)
        if position.shape != (3,) or velocity.shape != (3,):
            raise ValueError(
                f"Некорректная размерность состояния {name}: "
                f"position={position.shape}, velocity={velocity.shape}"
            )
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
            raise FloatingPointError(
                f"Состояние массивного тела {name} содержит NaN/Inf на JD {jd:.12f}"
            )
        states[name] = (position, velocity, float(gm))
    if not states:
        raise ValueError("Для расчёта ЭИХ не найдено массивных тел")
    return states


def _newtonian_accelerations(massive_states):
    """Ньютоновские барицентрические ускорения массивных тел для членов ЭИХ."""
    accelerations = {}
    for name_a, (x_a, _v_a, _gm_a) in massive_states.items():
        a_newton = np.zeros(3)
        for name_b, (x_b, _v_b, gm_b) in massive_states.items():
            if name_b == name_a:
                continue
            delta = x_b - x_a
            distance = _safe_vector_norm3(
                delta, f"_newtonian_accelerations: {name_a} - {name_b}"
            )
            if distance <= 1e-15:
                raise ValueError(f"Совпадающие координаты тел {name_a} и {name_b}")
            a_newton += gm_b * delta / distance**3
        accelerations[name_a] = a_newton
    return accelerations


def _potential_sums(massive_states):
    """Потенциальные суммы для каждого массивного тела на заданном JD."""
    potentials = {}
    for name_a, (x_a, _v_a, _gm_a) in massive_states.items():
        value = 0.0
        for name_b, (x_b, _v_b, gm_b) in massive_states.items():
            if name_b == name_a:
                continue
            distance = _safe_vector_norm3(
                x_a - x_b, f"_potential_sums: {name_a} - {name_b}"
            )
            if distance > 1e-15:
                value += gm_b / distance
        potentials[name_a] = value
    return potentials


EIH_DIAGNOSTIC_CALLS = 0


def eih_barycentric_acceleration(x_a, v_a, jd, bodies, massive_states=None,
                                  newtonian_accelerations=None, body_a_name=None,
                                  potential_sums=None):
    """Барицентрическое ускорение тела A по уравнениям ЭИХ в 1PN-приближении.

    Тело A может быть пробным (MESSENGER) или одним из массивных тел (Меркурий).
    В членах ЭИХ ускорения тел-источников заменяются их ньютоновскими значениями,
    что соответствует стандартной реализации 1PN уравнений движения.
    
    ОПТИМИЗАЦИЯ: Полностью переписана на скалярную арифметику для исключения 
    Access Violation при работе с NumPy в глубоком стеке вызовов DP8 на Windows.
    """
    if massive_states is None:
        massive_states = _massive_body_states(jd, bodies)
    if newtonian_accelerations is None:
        newtonian_accelerations = _newtonian_accelerations(massive_states)
    if potential_sums is None:
        potential_sums = _potential_sums(massive_states)

    # Преобразуем входные состояния в списки скаляров НЕМЕДЛЕННО.
    # Это гарантирует отсутствие любых np.array операций ниже.
    try:
        xa = [float(x_a[0]), float(x_a[1]), float(x_a[2])]
        va = [float(v_a[0]), float(v_a[1]), float(v_a[2])]
    except (IndexError, TypeError, ValueError) as e:
        raise FloatingPointError(f"Некорректное состояние тела {body_a_name or 'MESSENGER'} "
                                 f"на JD {jd:.12f}: не удалось преобразовать в скаляры ({e})")

    # Безопасная проверка конечности без NumPy reduction
    for val in xa + va:
        if not math.isfinite(val):
            raise FloatingPointError(f"EIH non-finite input at JD {jd}: {val}")

    # Санитизация состояний массивных тел (без создания временных np.array)
    safe_massive_states = {}
    for name, (pos, vel, gm) in massive_states.items():
        # Извлекаем скаляры напрямую, минуя np.asarray / .flags / .strides
        try:
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
            gmv = float(gm)
        except (IndexError, TypeError, ValueError) as e:
            raise FloatingPointError(
                f"Некорректные данные массивного тела {name} в EIH, JD={jd:.12f}; {e}"
            )
        
        if not all(math.isfinite(v) for v in [px, py, pz, vx, vy, vz, gmv]):
            raise FloatingPointError(
                f"Non-finite state in EIH input for {name} at JD {jd:.12f}"
            )
            
        safe_massive_states[name] = ((px, py, pz), (vx, vy, vz), gmv)
    
    massive_states = safe_massive_states
    c2 = C_AU_DAY * C_AU_DAY
    
    # Вычисление потенциала для тела A (скалярно)
    potential_a = 0.0
    for name_c, (xc, _vc, gm_c) in massive_states.items():
        if name_c == body_a_name:
            continue
        dx = xa[0] - xc[0]
        dy = xa[1] - xc[1]
        dz = xa[2] - xc[2]
        r_ac = math.sqrt(dx*dx + dy*dy + dz*dz)
        if r_ac > 1e-15:
            potential_a += gm_c / r_ac

    # Основной цикл ЭИХ — ТОЛЬКО скалярная арифметика
    ax_total = 0.0
    ay_total = 0.0
    az_total = 0.0
    
    for name_b, (xb, vb, gm_b) in massive_states.items():
        if name_b == body_a_name:
            continue
            
        xb_x, xb_y, xb_z = xb
        vb_x, vb_y, vb_z = vb
        
        # Вектор от A к B
        delta_x = xb_x - xa[0]
        delta_y = xb_y - xa[1]
        delta_z = xb_z - xa[2]
        
        distance_sq = delta_x*delta_x + delta_y*delta_y + delta_z*delta_z
        distance = math.sqrt(distance_sq)
        
        if distance <= 1e-15:
            raise ValueError(f"Совпадающие координаты тела A и {name_b}")
            
        inv_dist3 = 1.0 / (distance_sq * distance)
        inv_dist2_c2 = 1.0 / (distance_sq * c2)
        
        # Скалярные произведения скоростей
        va2 = va[0]*va[0] + va[1]*va[1] + va[2]*va[2]
        vb2 = vb_x*vb_x + vb_y*vb_y + vb_z*vb_z
        vavb = va[0]*vb_x + va[1]*vb_y + va[2]*vb_z
        
        # Единичный вектор n_ab = (x_A - x_B) / r_AB
        n_ab_x = -delta_x / distance
        n_ab_y = -delta_y / distance
        n_ab_z = -delta_z / distance
        
        n_vb = n_ab_x*vb_x + n_ab_y*vb_y + n_ab_z*vb_z
        
        # Ускорение тела B (из кэша ньютоновских ускорений)
        ab = newtonian_accelerations[name_b]
        ab_x, ab_y, ab_z = float(ab[0]), float(ab[1]), float(ab[2])
        
        # Потенциал тела B
        potential_b = potential_sums[name_b]
        
        # Скалярное произведение (x_b - x_a) @ a_b
        dot_delta_ab = delta_x*ab_x + delta_y*ab_y + delta_z*ab_z
        
        # Скобка ЭИХ
        bracket = (va2 + 2.0*vb2 - 4.0*vavb 
                   - 1.5*(n_vb*n_vb) 
                   - 4.0*potential_a - potential_b
                   + 0.5 * dot_delta_ab)
        
        # Коэффициенты
        coeff_newton = gm_b * inv_dist3
        coeff_1pn_pos = coeff_newton * bracket / c2
        
        # Скоростной фактор: n_ab @ (4*v_a - 3*v_b)
        vel_factor = (n_ab_x*(4.0*va[0] - 3.0*vb_x) + 
                      n_ab_y*(4.0*va[1] - 3.0*vb_y) + 
                      n_ab_z*(4.0*va[2] - 3.0*vb_z))
        
        coeff_vel = gm_b * vel_factor * inv_dist2_c2
        coeff_ab = 7.0 * gm_b / (2.0 * distance * c2)
        
        # Накопление ускорения компонентно (без временных массивов)
        ax_total += coeff_newton*delta_x + coeff_1pn_pos*delta_x + coeff_vel*(va[0]-vb_x) + coeff_ab*ab_x
        ay_total += coeff_newton*delta_y + coeff_1pn_pos*delta_y + coeff_vel*(va[1]-vb_y) + coeff_ab*ab_y
        az_total += coeff_newton*delta_z + coeff_1pn_pos*delta_z + coeff_vel*(va[2]-vb_z) + coeff_ab*ab_z

    return np.array([ax_total, ay_total, az_total], dtype=np.float64)


def acceleration(r, v, jd, bodies, environment=None):
    """Относительное ускорение MESSENGER относительно Меркурия из ЭИХ (1PN).

    environment позволяет переиспользовать планетные состояния и ускорение
    Меркурия во всех вычислениях конечных разностей одной стадии DP8.
    """
    if environment is None:
        r_mer = np.asarray(bodies["Mercury"][0](jd), dtype=float)
        v_mer = np.asarray(bodies["Mercury"][1](jd), dtype=float)
        massive_states = _massive_body_states(jd, bodies)
        newtonian_accelerations = _newtonian_accelerations(massive_states)
        potential_sums = _potential_sums(massive_states)
        a_mer_ssb = eih_barycentric_acceleration(
            r_mer, v_mer, jd, bodies, massive_states, newtonian_accelerations,
            body_a_name="Mercury", potential_sums=potential_sums
        )
    else:
        r_mer = environment["r_mer"]
        v_mer = environment["v_mer"]
        massive_states = environment["massive_states"]
        newtonian_accelerations = environment["newtonian_accelerations"]
        potential_sums = environment["potential_sums"]
        a_mer_ssb = environment["a_mer_ssb"]

    r_sc = r_mer + np.asarray(r, dtype=float)
    v_sc = v_mer + np.asarray(v, dtype=float)
    a_sc_ssb = eih_barycentric_acceleration(
        r_sc, v_sc, jd, bodies, massive_states, newtonian_accelerations,
        potential_sums=potential_sums
    )
    return a_sc_ssb - a_mer_ssb


def test_eih_stability(bodies, relative_state, jd, repeats=1000):
    """Многократно вычисляет EIH на неизменном состоянии для диагностики падения."""
    relative_state = np.array(relative_state, dtype=np.float64, copy=True)
    if relative_state.shape != (6,) or not np.all(np.isfinite(relative_state)):
        raise ValueError("Для теста EIH требуется конечный relative_state формы (6,)")
    if repeats < 1:
        raise ValueError("Число повторений теста EIH должно быть положительным")

    r_mer = np.array(bodies["Mercury"][0](jd), dtype=np.float64, copy=True)
    v_mer = np.array(bodies["Mercury"][1](jd), dtype=np.float64, copy=True)
    massive_states = _massive_body_states(jd, bodies)
    newtonian_accelerations = _newtonian_accelerations(massive_states)
    potential_sums = _potential_sums(massive_states)
    a_mer_ssb = eih_barycentric_acceleration(
        r_mer, v_mer, jd, bodies, massive_states, newtonian_accelerations,
        body_a_name="Mercury", potential_sums=potential_sums
    )
    environment = {
        "r_mer": r_mer,
        "v_mer": v_mer,
        "massive_states": massive_states,
        "newtonian_accelerations": newtonian_accelerations,
        "potential_sums": potential_sums,
        "a_mer_ssb": a_mer_ssb,
    }

    print("\nТЕСТ УСТОЙЧИВОСТИ EIH")
    print(f"JD: {jd:.12f}; повторений: {repeats}")
    print("Состояние MESSENGER относительно Меркурия [AU, AU/day]:")
    print(np.array2string(relative_state, precision=16))

    first_acceleration = None
    for index in range(repeats):
        current_acceleration = acceleration(
            relative_state[:3], relative_state[3:], jd, bodies, environment
        )
        if current_acceleration.shape != (3,) or not np.all(np.isfinite(current_acceleration)):
            raise FloatingPointError(
                f"Некорректное ускорение EIH на повторении {index + 1}: "
                f"{current_acceleration!r}"
            )
        if first_acceleration is None:
            first_acceleration = current_acceleration.copy()
        elif not np.array_equal(current_acceleration, first_acceleration):
            if not np.allclose(current_acceleration, first_acceleration, rtol=1e-13, atol=1e-15):
                raise RuntimeError(
                    f"EIH даёт разные результаты на одинаковом состоянии; "
                    f"повторение {index + 1}"
                )
        if (index + 1) % max(1, repeats // 10) == 0:
            print(f"  Выполнено {index + 1}/{repeats} вычислений EIH")

    print("Тест EIH завершён без ошибки.")
    print("Ускорение [AU/day^2]:", np.array2string(first_acceleration, precision=16))
    return first_acceleration


# Таблица Бутчера Dormand–Prince 8-го порядка (DP8).
# Коэффициенты хранятся как точные рациональные числа SymPy,
# а перед интегрированием один раз преобразуются в float.
Butcher_dict = {
    'DP8': (
        [
            ['0'],
            ['1/18', '1/18'],
            ['1/12', '1/48', '1/16'],
            ['1/8', '1/32', '0', '3/32'],
            ['5/16', '5/16', '0', '-75/64', '75/64'],
            ['3/8', '3/80', '0', '0', '3/16', '3/20'],
            ['59/400', '29443841/614563906', '0', '0', '77736538/692538347', '-28693883/1125000000', '23124283/1800000000'],
            ['93/200', '16016141/946692911', '0', '0', '61564180/158732637', '22789713/633445777', '545815736/2771057229', '-180193667/1043307555'],
            ['5490023248/9719169821', '39632708/573591083', '0', '0', '-433636366/683701615', '-421739975/2616292301', '100302831/723423059', '790204164/839813087', '800635310/3783071287'],
            ['13/20', '246121993/1340847787', '0', '0', '-37695042795/15268766246', '-309121744/1061227803', '-12992083/490766935', '6005943493/2108947869', '393006217/1396673457', '123872331/1001029789'],
            ['1201146811/1299019798', '-1028468189/846180014', '0', '0', '8478235783/508512852', '1311729495/1432422823', '-10304129995/1701304382', '-48777925059/3047939560', '15336726248/1032824649', '-45442868181/3398467696', '3065993473/597172653'],
            ['1', '185892177/718116043', '0', '0', '-3185094517/667107341', '-477755414/1098053517', '-703635378/230739211', '5731566787/1027545527', '5232866602/850066563', '-4093664535/808688257', '3962137247/1805957418', '65686358/487910083'],
            ['1', '403863854/491063109', '0', '0', '-5068492393/434740067', '-411421997/543043805', '652783627/914296604', '11173962825/925320556', '-13158990841/6184727034', '3936647629/1978049680', '-160528059/685178525', '248638103/1413531060', '0'],
        ],
        ['', '14005451/335480064', '0', '0', '0', '0', '-59238493/1068277825', '181606767/758867731', '561292985/797845732', '-1041891430/1371343529', '760417239/1151165299', '118820643/751138087', '-528747749/2220607170', '1/4'],
        8
    )
}


def _prepare_dp8_tableau():
    rows, weights, order = Butcher_dict['DP8']
    stage_count = len(rows)
    c = np.array([float(sp.Rational(row[0])) for row in rows], dtype=float)
    a = np.zeros((stage_count, stage_count), dtype=float)
    for i, row in enumerate(rows):
        for j, value in enumerate(row[1:]):
            a[i, j] = float(sp.Rational(value))
    b = np.array([float(sp.Rational(value)) for value in weights[1:]], dtype=float)
    if len(b) != stage_count:
        raise ValueError('Некорректная таблица Бутчера DP8: число весов не совпадает с числом стадий')
    return a, b, c, order


DP8_A, DP8_B, DP8_C, DP8_ORDER = _prepare_dp8_tableau()


def rk8_step(state, jd, dt_days, bodies):
    """Один фиксированный шаг явного метода Рунге–Кутты DP8 по таблице Бутчера."""
    stages = []
    for i in range(len(DP8_B)):
        stage_state = state.copy()
        if i:
            weighted_sum = np.zeros_like(state)
            for j in range(i):
                if DP8_A[i, j] != 0.0:
                    weighted_sum += DP8_A[i, j] * stages[j]
            stage_state += dt_days * weighted_sum

        stage_jd = jd + DP8_C[i] * dt_days
        r_stage = stage_state[:3]
        v_stage = stage_state[3:]
        derivative = np.concatenate((v_stage, acceleration(r_stage, v_stage, stage_jd, bodies)))
        stages.append(derivative)

    result = state.copy()
    for i, weight in enumerate(DP8_B):
        if weight != 0.0:
            result += dt_days * weight * stages[i]
    return result


def integrate_rk8(r0, v0, start_jd, end_jd, dt_hours, bodies, output_times):
    """Интегрирование фиксированным шагом исключительно методом Рунге–Кутты DP8."""
    dt_days = dt_hours / 24.0
    total_steps_float = (end_jd - start_jd) / dt_days
    total_steps = int(round(total_steps_float))
    if not np.isclose(total_steps_float, total_steps, rtol=0.0, atol=1e-7):
        raise ValueError('Интервал интегрирования должен быть кратен шагу dt_hours')

    output_times = np.asarray(output_times, dtype=float)
    output_indices = np.rint((output_times - start_jd) / dt_days).astype(int)
    if np.any(output_indices < 0) or np.any(output_indices > total_steps):
        raise ValueError('Время вывода выходит за пределы интервала интегрирования')
    if not np.allclose(start_jd + output_indices * dt_days, output_times, rtol=0.0, atol=1e-8):
        raise ValueError('Моменты output_times должны совпадать с узлами шага интегрирования')

    states_by_index = {}
    wanted = set(output_indices.tolist())
    state = np.concatenate((r0, v0)).astype(float)
    jd = float(start_jd)
    if 0 in wanted:
        states_by_index[0] = state.copy()

    for step_index in range(1, total_steps + 1):
        state = rk8_step(state, jd, dt_days, bodies)
        jd = start_jd + step_index * dt_days
        if step_index in wanted:
            states_by_index[step_index] = state.copy()

    return np.array([states_by_index[index] for index in output_indices])


# 4. ВЫЧИСЛЕНИЕ МАТРИЦЫ ПЕРЕХОДА 
def compute_state_transition_matrix(r0, v0, start_jd, end_jd, dt_hours, bodies,
                                   output_file="state_transition_matrix.csv",
                                   calculate_phi=True,
                                   checkpoint_file="phi_checkpoint.npz",
                                   checkpoint_every_steps=250,
                                   resume=True):
    """Интегрирует траекторию и матрицу перехода совместно.

    Матрица Phi удовлетворяет вариационному уравнению:
        dPhi/dt = A(t) @ Phi,
        A = [[0, I], [da/dr, da/dv]].

    Якобиан ускорения вычисляется прямыми разностями по шести компонентам
    текущего состояния. Это требует 6 дополнительных вычислений ускорения
    на стадию DP8 вместо повторного интегрирования 12 отдельных траекторий.
    """
    print("ВЫЧИСЛЕНИЕ МАТРИЦЫ ПЕРЕХОДА СОСТОЯНИЯ")
    print("Метод: совместное интегрирование траектории и вариационных уравнений")

    dt_days = dt_hours / 24.0
    steps_float = (end_jd - start_jd) / dt_days
    steps = int(round(steps_float))
    duration_hours = (end_jd - start_jd) * 24.0
    steps_float = duration_hours / dt_hours
    steps = int(round(steps_float))

    # Допускаем небольшую погрешность представления JD в float.
    if abs(steps_float - steps) > 1e-5:
        raise ValueError("Интервал интегрирования должен быть кратен шагу dt_hours")

    integration_end_jd = start_jd + steps * dt_days
    output_stride = max(1, int(round(0.5 / dt_hours)))
    sample_indices = list(range(0, steps + 1, output_stride))
    if sample_indices[-1] != steps:
        sample_indices.append(steps)
    nominal_times = start_jd + np.asarray(sample_indices, dtype=float) * dt_days

    if not calculate_phi:
        print("\nДИАГНОСТИЧЕСКИЙ РЕЖИМ: ИНТЕГРИРОВАНИЕ БЕЗ МАТРИЦЫ PHI")
        print("Интегрируются только 6 компонент состояния MESSENGER.")
        states_by_index = {0: np.concatenate((r0, v0)).astype(np.float64, copy=True)}
        wanted_indices = set(sample_indices)
        state = states_by_index[0].copy()
        for step_index in range(1, steps + 1):
            step_jd = start_jd + (step_index - 1) * dt_days
            state = rk8_step(state, step_jd, dt_days, bodies)
            if not np.all(np.isfinite(state)):
                raise FloatingPointError(
                    f"Неконечное состояние без Phi на шаге {step_index}/{steps}; "
                    f"JD={step_jd:.12f}; state={state!r}"
                )
            if step_index in wanted_indices:
                states_by_index[step_index] = state.copy()
            if step_index % max(1, steps // 20) == 0 or step_index == steps:
                print(f"  Без Phi: {step_index}/{steps} шагов "
                      f"({100.0 * step_index / steps:.1f}%)")
        nominal_states = np.asarray(
            [states_by_index[index] for index in sample_indices], dtype=np.float64
        )
        print(f"Интегрирование без Phi завершено: {len(nominal_times)} контрольных точек.")
        return {
            "state_matrices": None,
            "Phi_rr_all": None,
            "Phi_vr_all": None,
            "final_state_matrix": None,
            "times": nominal_times,
            "nominal_states": nominal_states,
        }

    # Шаги разностей подобраны так, чтобы превышать шум округления float64,
    # но оставаться малыми относительно масштаба орбиты и скорости.
    epsilon_position = 1e-9       # AU, около 150 м
    epsilon_velocity = 1e-8       # AU/day, около 1.73 мм/с
    epsilons = np.array([epsilon_position] * 3 + [epsilon_velocity] * 3)

    print(f"Шаг интегрирования: {dt_hours} часа")
    print(f"Эпсилон для положения: {epsilon_position:.3e} AU")
    print(f"Эпсилон для скорости: {epsilon_velocity:.3e} AU/day")
    print("Число интегрируемых уравнений: 42 (6 состояния + 36 элементов Phi)")
    print("На каждой стадии DP8: 1 основное + 6 вспомогательных вычислений ускорения")

    diagnostic_step = 0
    diagnostic_stage = -1

    def augmented_derivative(augmented_state, jd):
        # Подробная диагностика вариационных уравнений. Номер шага и стадии
        # выводится до вычислений, чтобы лог сохранил последнюю достигнутую точку.
        if diagnostic_step and diagnostic_step % 250 == 0:
            print(
                f"[PHI DEBUG] шаг={diagnostic_step}/{steps}, "
                f"стадия DP8={diagnostic_stage + 1}/{len(DP8_B)}, JD={jd:.12f}",
                flush=True
            )
        if not np.all(np.isfinite(augmented_state[6:])):
            raise FloatingPointError(
                f"Неконечная Phi до вычисления производной: шаг={diagnostic_step}, "
                f"стадия={diagnostic_stage + 1}, JD={jd:.12f}"
            )
        # Перехватываем переполнение/NaN до передачи координат в динамическую
        # модель и выводим эпоху и текущие компоненты состояния.
        if not all(math.isfinite(float(value)) for value in augmented_state[:6]):
            raise FloatingPointError(
                f"Неконечное состояние MESSENGER на стадии DP8, JD={jd:.12f}: "
                f"state={augmented_state[:6]!r}"
            )
        state = augmented_state[:6]
        phi = augmented_state[6:].reshape(6, 6)
        position = state[:3]
        velocity = state[3:]

        # Планетные состояния и ускорение Меркурия не зависят от
        # возмущаемого состояния MESSENGER: вычисляем их один раз на стадию.
        r_mer = np.asarray(bodies["Mercury"][0](jd), dtype=float)
        v_mer = np.asarray(bodies["Mercury"][1](jd), dtype=float)
        massive_states = _massive_body_states(jd, bodies)
        newtonian_accelerations = _newtonian_accelerations(massive_states)
        potential_sums = _potential_sums(massive_states)
        a_mer_ssb = eih_barycentric_acceleration(
            r_mer, v_mer, jd, bodies, massive_states, newtonian_accelerations,
            body_a_name="Mercury", potential_sums=potential_sums
        )
        environment = {
            "r_mer": r_mer,
            "v_mer": v_mer,
            "massive_states": massive_states,
            "newtonian_accelerations": newtonian_accelerations,
            "potential_sums": potential_sums,
            "a_mer_ssb": a_mer_ssb,
        }

        acc = acceleration(position, velocity, jd, bodies, environment)
        jacobian = np.zeros((6, 6), dtype=float)
        jacobian[:3, 3:] = np.eye(3)

        # Прямые разности: шесть дополнительных ускорений MESSENGER.
        for column in range(6):
            shifted = state.copy()
            shifted[column] += epsilons[column]
            shifted_acc = acceleration(
                shifted[:3], shifted[3:], jd, bodies, environment
            )
            jacobian[3:, column] = (shifted_acc - acc) / epsilons[column]

        if not np.all(np.isfinite(jacobian)):
            raise FloatingPointError(
                f"Неконечный Якобиан: шаг={diagnostic_step}, "
                f"стадия={diagnostic_stage + 1}, JD={jd:.12f}"
            )
        # Умножение 6x6 выполняем обычными циклами Python.
        # Это исключает вызов BLAS из операции jacobian @ phi.
        phi_derivative = np.empty((6, 6), dtype=np.float64)

        for row in range(6):
            for col in range(6):
                value = 0.0
                for k in range(6):
                    value += float(jacobian[row, k]) * float(phi[k, col])
                phi_derivative[row, col] = value

        if not all(math.isfinite(float(value)) for value in phi_derivative.flat):
            max_phi = max(abs(float(value)) for value in phi.flat)
            max_derivative = max(
                abs(float(value)) for value in phi_derivative.flat
            )
            raise FloatingPointError(
                f"Неконечная производная Phi: шаг={diagnostic_step}, "
                f"стадия={diagnostic_stage + 1}, JD={jd:.12f}; "
                f"max|Phi|={max_phi:.6e}; "
                f"max|A@Phi|={max_derivative:.6e}"
            )
        state_derivative = np.concatenate((velocity, acc))
        return np.concatenate((state_derivative, phi_derivative.ravel()))

    def augmented_rk8_step(augmented_state, jd, step_number):
        nonlocal diagnostic_step, diagnostic_stage
        diagnostic_step = step_number
        stages = []
        for i in range(len(DP8_B)):
            stage_state = augmented_state.copy()
            if i:
                weighted_sum = np.zeros_like(augmented_state)
                for j in range(i):
                    if DP8_A[i, j] != 0.0:
                        weighted_sum += DP8_A[i, j] * stages[j]
                stage_state += dt_days * weighted_sum
            stage_jd = jd + DP8_C[i] * dt_days
            diagnostic_stage = i
            stages.append(augmented_derivative(stage_state, stage_jd))

        result = augmented_state.copy()
        for i, weight in enumerate(DP8_B):
            if weight != 0.0:
                result += dt_days * weight * stages[i]
        return result

    augmented_state = np.concatenate((np.asarray(r0, dtype=float),
                                       np.asarray(v0, dtype=float),
                                       np.eye(6).ravel()))
    states_by_index = {0: augmented_state.copy()}
    wanted = set(sample_indices)
    last_completed_step = 0

    def save_checkpoint(step_number, current_state):
        """Атомарно сохраняет состояние интегратора и уже собранные выборки."""
        indices = np.array(sorted(states_by_index), dtype=np.int64)
        values = np.array([states_by_index[int(i)] for i in indices], dtype=np.float64)
        temp_name = checkpoint_file + ".tmp"
        with open(temp_name, "wb") as checkpoint_stream:
            np.savez_compressed(
                checkpoint_stream,
                step=np.array(step_number, dtype=np.int64),
                augmented_state=np.asarray(current_state, dtype=np.float64),
                sampled_indices=indices,
                sampled_augmented=values,
                start_jd=np.array(start_jd, dtype=np.float64),
                end_jd=np.array(integration_end_jd, dtype=np.float64),
                dt_hours=np.array(dt_hours, dtype=np.float64),
                initial_state=np.concatenate((np.asarray(r0, dtype=np.float64),
                                              np.asarray(v0, dtype=np.float64))),
                kernel_signature=np.array(repr(_kernel_signature())),
            )
            checkpoint_stream.flush()
            os.fsync(checkpoint_stream.fileno())
        os.replace(temp_name, checkpoint_file)

    if resume and os.path.isfile(checkpoint_file):
        try:
            with np.load(checkpoint_file, allow_pickle=False) as saved:
                compatible = (
                    float(saved["start_jd"]) == float(start_jd)
                    and float(saved["end_jd"]) == float(integration_end_jd)
                    and float(saved["dt_hours"]) == float(dt_hours)
                    and np.array_equal(
                        np.asarray(saved["initial_state"], dtype=np.float64),
                        np.concatenate((np.asarray(r0, dtype=np.float64),
                                        np.asarray(v0, dtype=np.float64)))
                    )
                    and str(saved["kernel_signature"].item()) == repr(_kernel_signature())
                )
                if compatible:
                    candidate_step = int(saved["step"])
                    candidate_state = np.asarray(saved["augmented_state"], dtype=np.float64)
                    candidate_indices = np.asarray(saved["sampled_indices"], dtype=np.int64)
                    candidate_values = np.asarray(saved["sampled_augmented"], dtype=np.float64)
                    if (0 <= candidate_step <= steps and candidate_state.shape == (42,)
                            and candidate_values.shape == (len(candidate_indices), 42)
                            and np.all(np.isfinite(candidate_state))):
                        augmented_state = candidate_state.copy()
                        last_completed_step = candidate_step
                        states_by_index = {
                            int(index): value.copy()
                            for index, value in zip(candidate_indices, candidate_values)
                        }
                        print(f"\nВосстановление из контрольной точки: шаг {last_completed_step}/{steps}")
                    else:
                        print("Контрольная точка повреждена или имеет неверную размерность; расчёт начнётся сначала.")
                else:
                    print("Параметры расчёта не совпадают с контрольной точкой; расчёт начнётся сначала.")
        except Exception as error:
            print(f"Не удалось прочитать контрольную точку ({error}); расчёт начнётся сначала.")

    print("\nИнтегрирование траектории и матрицы перехода...")
    print(f"Контрольная точка: каждые {checkpoint_every_steps} шагов -> {checkpoint_file}")

    jd = start_jd + last_completed_step * dt_days
    for step_index in range(last_completed_step + 1, steps + 1):
        augmented_state = augmented_rk8_step(augmented_state, jd, step_index)
        if not all(math.isfinite(float(value)) for value in augmented_state):
            state_values = augmented_state[:6]
            phi_values = augmented_state[6:]
            finite_phi = all(math.isfinite(float(value)) for value in phi_values)
            raise FloatingPointError(
                f"Неконечный результат шага интегрирования {step_index}/{steps}; "
                f"JD={jd:.12f}; state={state_values!r}; "
                f"матрица Phi конечна={finite_phi}"
            )
        jd = start_jd + step_index * dt_days
        if step_index in wanted:
            states_by_index[step_index] = augmented_state.copy()
        if (step_index % max(1, int(checkpoint_every_steps)) == 0
                or step_index == steps):
            save_checkpoint(step_index, augmented_state)
            print(f"  Контрольная точка сохранена: шаг {step_index}/{steps}", flush=True)
        if step_index % 250 == 0 or step_index == steps:
            phi_now = augmented_state[6:].reshape(6, 6)
            print(
                f"  Phi DEBUG: шаг {step_index}/{steps}; "
                f"max|state|={np.max(np.abs(augmented_state[:6])):.6e}; "
                f"max|Phi|={np.max(np.abs(phi_now)):.6e}; "
                f"||Phi||_inf={np.linalg.norm(phi_now, ord=np.inf):.6e}",
                flush=True
            )
        if step_index % output_stride == 0 or step_index == steps:
            print(f"  Выполнено {step_index}/{steps} шагов ({100.0 * step_index / steps:.1f}%)")

    sampled = np.array([states_by_index[index] for index in sample_indices])
    nominal_states = sampled[:, :6]
    state_matrices = sampled[:, 6:].reshape(-1, 6, 6)

    identity_error = np.linalg.norm(state_matrices[0] - np.eye(6), ord=np.inf)
    print(f"\nПроверка Phi(t0, t0) = I: максимальная ошибка {identity_error:.3e}")

    Phi_rr_all = state_matrices[:, :3, :3]
    Phi_vr_all = state_matrices[:, 3:, :3]
    final_state_matrix = state_matrices[-1]

    print(f"\nСохранение результатов в {output_file}...")
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["State Transition Matrix Data"])
        writer.writerow([f"Start JD: {start_jd}"])
        writer.writerow([f"End JD: {integration_end_jd}"])
        writer.writerow([f"Epsilon position (AU): {epsilon_position}"])
        writer.writerow([f"Epsilon velocity (AU/day): {epsilon_velocity}"])
        writer.writerow(["Jacobian: forward finite differences at every DP8 stage"])
        writer.writerow([f"Number of time points: {len(nominal_times)}"])
        writer.writerow([])

        writer.writerow(["TIME_POINTS"])
        for t in nominal_times:
            writer.writerow([t])
        writer.writerow([])

        writer.writerow(["NOMINAL_STATES"])
        for i in range(len(nominal_times)):
            writer.writerow([nominal_times[i]] + list(nominal_states[i]))
        writer.writerow([])

        writer.writerow(["STATE_MATRICES"])
        writer.writerow(["time_index,row,col,value"])
        for t_idx in range(len(nominal_times)):
            for i in range(6):
                for j in range(6):
                    writer.writerow([t_idx, i, j, state_matrices[t_idx, i, j]])
        writer.writerow([])

        writer.writerow(["FINAL_STATE_MATRIX"])
        writer.writerow(["row,col,value"])
        for i in range(6):
            for j in range(6):
                writer.writerow([i, j, final_state_matrix[i, j]])
        writer.writerow([])

        writer.writerow(["PHI_RR_ALL"])
        writer.writerow(["time_index,i,j,value"])
        for t_idx in range(len(nominal_times)):
            for i in range(3):
                for j in range(3):
                    writer.writerow([t_idx, i, j, Phi_rr_all[t_idx, i, j]])
        writer.writerow([])

        writer.writerow(["PHI_VR_ALL"])
        writer.writerow(["time_index,i,j,value"])
        for t_idx in range(len(nominal_times)):
            for i in range(3):
                for j in range(3):
                    writer.writerow([t_idx, i, j, Phi_vr_all[t_idx, i, j]])

    Phi_rr = final_state_matrix[:3, :3]
    Phi_rv = final_state_matrix[:3, 3:]
    Phi_vr = final_state_matrix[3:, :3]
    Phi_vv = final_state_matrix[3:, 3:]
    print(f"\nМатрица перехода сохранена в {output_file}.")
    print(f"  Размер state_matrices: {state_matrices.shape}")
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
    """Строит 3D график орбит и график разницы между расчётными данными и SPICE-эфемеридой"""
    
    if isinstance(data, str):
        data = np.load(data)
    
    traj_sc = data['sc_positions']      # наши посчитанные координаты
    traj_jpl = data['messenger_ephemeris']  # координаты из SPICE
    times = data['times']                # временные метки
    
    # Внутренние данные хранятся в AU; для графиков переводим расстояния в км.
    traj_sc_km = traj_sc * AU_KM
    traj_jpl_km = traj_jpl * AU_KM
    pos_diff = np.linalg.norm(traj_sc - traj_jpl, axis=1)
    pos_diff_km = pos_diff * AU_KM
    
    # Создаем фигуру с двумя subplots
    fig = plt.figure(figsize=(15, 6))
    
    # 1. 3D график орбит (без изменений)
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Строим наши посчитанные координаты (синяя линия)
    ax1.plot(traj_sc_km[:, 0], traj_sc_km[:, 1], traj_sc_km[:, 2],
            'b-', linewidth=1.5, alpha=0.7, label='Наши расчеты')
    
    # Строим JPL координаты (красная линия)
    ax1.plot(traj_jpl_km[:, 0], traj_jpl_km[:, 1], traj_jpl_km[:, 2],
            'r--', linewidth=1.5, alpha=0.7, label='SPICE-эфемерида')
    
    # Начальные точки
    ax1.scatter(traj_sc_km[0, 0], traj_sc_km[0, 1], traj_sc_km[0, 2],
               color='blue', s=30, marker='o', label='Начало (расчет)')
    ax1.scatter(traj_jpl_km[0, 0], traj_jpl_km[0, 1], traj_jpl_km[0, 2],
               color='red', s=30, marker='s', label='Начало (SPICE)')
    
    # Конечные точки
    ax1.scatter(traj_sc_km[-1, 0], traj_sc_km[-1, 1], traj_sc_km[-1, 2],
               color='blue', s=30, marker='^', label='Конец (расчет)')
    ax1.scatter(traj_jpl_km[-1, 0], traj_jpl_km[-1, 1], traj_jpl_km[-1, 2],
               color='red', s=30, marker='v', label='Конец (SPICE)')

    ax1.set_xlabel('X (км)')
    ax1.set_ylabel('Y (км)')
    ax1.set_zlabel('Z (км)')
    ax1.set_title('Орбиты MESSENGER: наши расчеты vs SPICE-эфемерида (SSB координаты)')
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
    diff_3days = pos_diff_km[mask_3days]
    
    # Строим график только для 3 суток
    ax2.plot(days_3days, diff_3days, 'g-', linewidth=2, alpha=0.8)
    ax2.fill_between(days_3days, 0, diff_3days, alpha=0.3, color='green')
    
    # Добавляем горизонтальную линию для средней разницы за 3 суток
    mean_diff_3days = diff_3days.mean()
    ax2.axhline(y=mean_diff_3days, color='r', linestyle='--', alpha=0.7, 
                label=f'Средняя: {mean_diff_3days:.6f} км')
    
    # Находим и отмечаем максимальную разницу за 3 суток
    if len(diff_3days) > 0:
        max_diff_3days = diff_3days.max()
        max_idx_3days = np.argmax(diff_3days)
        ax2.scatter(days_3days[max_idx_3days], max_diff_3days, color='red', s=50, zorder=5)
        ax2.annotate(f'Макс: {max_diff_3days:.6f} км',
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
        print(f"  Средняя разница позиций за 3 суток: {mean_diff_3days / AU_KM:.12e} AU ({mean_diff_3days:.6f} км)")
        print(f"  Максимальная разница позиций за 3 суток: {max_diff_3days / AU_KM:.12e} AU ({max_diff_3days:.6f} км)")
    
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    
    return traj_sc, traj_jpl, pos_diff


# 6. ЗАПУСК СИМУЛЯЦИИ
def save_messenger_orbit_file(times, positions, velocities, filename="messenger_orbit.txt"):
    """
    Сохраняет состояния MESSENGER в текстовом формате
    """
    print(f"\nСохранение векторной таблицы MESSENGER в {filename}...")
    
    with open(filename, 'w') as f:
        # Заголовок
        f.write("SPICE Vector Table for MESSENGER Spacecraft\n")
        f.write("=============================================\n")
        f.write("Reference frame: Solar System Barycenter (SSB)\n")
        f.write("Units: AU, AU/day\n")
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
            
            f.write(f"{t:.15f}, {x:.15f}, {y:.15f}, {z:.15f}, "
                   f"{vx:.15f}, {vy:.15f}, {vz:.15f}\n")
        
        f.write("$$EOE\n")
    
    print(f"  Сохранено {len(times)} точек")
    print(f"  Диапазон JD: {times[0]:.6f} – {times[-1]:.6f}")


def run_simulation(plot_results=True, save_plots=True, show_plots=True, 
                   start_jd=2457024.5, end_jd=2457028.5, dt_hours=0.002,
                   compute_state_matrix_separately=True,
                   spacecraft_file="msgr_final.bsp",
                   initial_state=None,
                   calculate_phi=True,
                   eih_test_repeats=0,
                   eih_test_only=False):
    """
    Запускает полную симуляцию движения MESSENGER"""
    print("Решение прямой задачи для космического аппарата")
    print("Файлы эфемерид: de442t.bsp и msgr_final.bsp")
    print(f"Период: {start_jd:.1f} – {end_jd:.1f} JD")
    print(f"Шаг интегрирования (максимальный): {dt_hours} часа")
    print("Модель движения: барицентрические уравнения Эйнштейна–Инфельда–Хоффмана")
    print("Метод интегрирования: Рунге–Кутта 8-го порядка ")

    dt_days = dt_hours / 24.0

    print("\n1. Загрузка эфемерид из SPICE")

    load_spice_kernels()

    # NAIF ID объектов. Все состояния запрашиваются относительно SSB (0).
    # Для Юпитера используется барицентр системы (ID 5), поскольку
    # ID 599 может отсутствовать в планетной эфемериде de442t.bsp.
    spice_targets = {
        "Sun": "10",
        "Mercury": "199",
        "Venus": "299",
        "Earth": "399",
        "Jupiter": "5",
        "Spacecraft": "-236"
    }

    body_gm = {
        "Sun": GM_SUN,
        "Mercury": GM_MERCURY,
        "Venus": GM_VENUS,
        "Earth": GM_EARTH,
        "Jupiter": GM_JUPITER
    }

    # ВАЖНО: формат каждой записи bodies:
    # (функция положения, функция скорости, гравитационный параметр GM).
    # Именно такой формат ожидают _massive_body_states(), acceleration()
    # и остальные функции интегратора.
    bodies = {}
    cached_planets = prepare_planetary_ephemeris_cache(start_jd, end_jd)
    validate_planetary_ephemeris_cache(cached_planets, start_jd, end_jd)

    for name, gm in body_gm.items():
        position_func, velocity_func = cached_planets[name]
        bodies[name] = (position_func, velocity_func, gm)

        if name == "Jupiter":
            print(f"  {name} (барицентр системы): SPICE NAIF ID {spice_targets[name]} (из кэша)")
        else:
            print(f"  {name}: SPICE NAIF ID {spice_targets[name]} (из кэша)")

    # MESSENGER — пробное тело с нулевой массой.
    spacecraft_pos, spacecraft_vel = make_spice_interpolators(
        spice_targets["Spacecraft"],
        find_neighbour=True
    )
    bodies["Spacecraft"] = (spacecraft_pos, spacecraft_vel, 0.0)

    print("\n2. Используем SPICE-эфемериду MESSENGER из msgr_final.bsp")

    # Начальные условия в системе Меркурия:
    # r = r_SC - r_Mercury, v = v_SC - v_Mercury.
    mercury_pos = bodies["Mercury"][0]
    mercury_vel = bodies["Mercury"][1]

    if initial_state is None:
        r = spacecraft_pos(start_jd) - mercury_pos(start_jd)
        v = spacecraft_vel(start_jd) - mercury_vel(start_jd)
        print("  Начальное состояние получено непосредственно из SPICE.")
    else:
        initial_state = np.asarray(initial_state, dtype=float)
        if initial_state.shape != (6,):
            raise ValueError(
                "initial_state должен содержать 6 элементов: "
                "x, y, z (AU), vx, vy, vz (AU/day)."
            )
        r = initial_state[:3].copy()
        v = initial_state[3:].copy()
        print("  Используется переданное скорректированное начальное состояние.")

    if eih_test_repeats:
        test_eih_stability(
            bodies=bodies,
            relative_state=np.concatenate((r, v)),
            jd=start_jd,
            repeats=int(eih_test_repeats),
        )
        if eih_test_only:
            print("Диагностический тест EIH завершён; интегрирование не запускалось.")
            return {"eih_test_passed": True}

    if calculate_phi:
        print("\n3. Совместное интегрирование траектории и матрицы перехода")
    else:
        print("\n3. Диагностическое интегрирование только траектории (без Phi)")

    # Сохраняем именно начальное состояние до интегрирования.
    r0_state = r.copy()
    v0_state = v.copy()

    state_matrix_results = compute_state_transition_matrix(
        r0=r0_state,
        v0=v0_state,
        start_jd=start_jd,
        end_jd=end_jd,
        dt_hours=dt_hours,
        bodies=bodies,
        output_file="state_transition_matrix.csv",
        calculate_phi=calculate_phi
    )

    # Номинальная траектория уже получена в рамках интегрирования 42 уравнений.
    trajectory_mask = state_matrix_results["times"] <= end_jd + 1e-10
    times = state_matrix_results["times"][trajectory_mask].tolist()
    integrated_states = state_matrix_results["nominal_states"][trajectory_mask]

    traj_sc = []
    traj_sc_vel = []
    traj_mer = []
    traj_earth = []
    traj_spacecraft_eph = []
    traj_spacecraft_eph_vel = []
    dist_mercury = []
    dist_earth = []
    dist_sun = []

    for jd, state in zip(times, integrated_states):
        relative_position = state[:3]
        relative_velocity = state[3:]

        r_mer = bodies["Mercury"][0](jd)
        v_mer = bodies["Mercury"][1](jd)
        pos_sc = relative_position + r_mer
        vel_sc = relative_velocity + v_mer

        traj_sc.append(pos_sc.copy())
        traj_sc_vel.append(vel_sc.copy())

        # Эфемерида MESSENGER нужна только для контрольного сравнения
        # в редких выходных точках, а не внутри интегратора.
        traj_spacecraft_eph.append(spacecraft_pos(jd).copy())
        traj_spacecraft_eph_vel.append(spacecraft_vel(jd).copy())

        ep = bodies["Earth"][0](jd)
        sun_pos = bodies["Sun"][0](jd)
        dist_mercury.append(np.linalg.norm(relative_position))
        dist_earth.append(np.linalg.norm(pos_sc - ep))
        dist_sun.append(np.linalg.norm(pos_sc - sun_pos))
        traj_mer.append(r_mer.copy())
        traj_earth.append(ep.copy())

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
    
    print(f"  Сравнение с SPICE-эфемеридой космического аппарата:")
    print(f"    Средняя разница позиций = {pos_diff.mean():.12e} AU ({pos_diff.mean() * AU_KM:.6f} км)")
    print(f"    Максимальная разница позиций = {pos_diff.max():.12e} AU ({pos_diff.max() * AU_KM:.6f} км)")
    
    # Разница скоростей
    vel_diff = np.linalg.norm(traj_sc_vel_array - traj_spacecraft_eph_vel_array, axis=1)  # Изменено здесь
    print(f"    Средняя разница скоростей = {vel_diff.mean():.12e} AU/day")
    print(f"    Максимальная разница скоростей = {vel_diff.max():.12e} AU/day")
    
    print(f"\n  КА–Меркурий:")
    print(f"    min = {dist_mercury.min():.12e} AU ({dist_mercury.min() * AU_KM:.6f} км)")
    print(f"    max = {dist_mercury.max():.12e} AU ({dist_mercury.max() * AU_KM:.6f} км)")
    
    alts = dist_mercury - R_MERCURY
    print(f"  Высота над Меркурием:")
    print(f"    min = {alts.min():.12e} AU ({alts.min() * AU_KM:.6f} км)")
    print(f"    max = {alts.max():.12e} AU ({alts.max() * AU_KM:.6f} км)")

    print(f"\n  КА–Земля:")
    print(f"    min = {dist_earth.min():.12e} AU ({dist_earth.min() * AU_KM:.6f} км)")
    print(f"    max = {dist_earth.max():.12e} AU ({dist_earth.max() * AU_KM:.6f} км)")

    print(f"\n  КА–Солнце:")
    print(f"    min = {dist_sun.min():.12e} AU ({dist_sun.min() * AU_KM:.6f} км)")
    print(f"    max = {dist_sun.max():.12e} AU ({dist_sun.max() * AU_KM:.6f} км)")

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
    print(f"  - spacecraft_orbit.txt (векторная таблица в текстовом формате)")
    
    # Файл матрицы создаётся только при расчёте Phi. Режим без Phi
    # предназначен для диагностики и не должен оставлять ложную матрицу.
    if state_matrix_results["state_matrices"] is not None:
        np.savez(
            "state_transition_matrix.npz",
            times=state_matrix_results["times"],
            state_matrices=state_matrix_results["state_matrices"],
            final_state_matrix=state_matrix_results["final_state_matrix"],
            nominal_states=state_matrix_results["nominal_states"]
        )
        print("Матрица перехода сохранена в state_transition_matrix.npz")
    else:
        print("Матрица перехода не рассчитывалась (диагностический режим без Phi).")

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
    """Проверяет загрузку сохранённой таблицы рассчитанной орбиты."""
    filename = "spacecraft_orbit.txt"
    print(f"\\nТестирование загрузки сохранённого файла {filename}...")

    try:
        with open(filename, "r", encoding="utf-8") as file:
            content = file.read()

        start = content.find("$$SOE")
        end = content.find("$$EOE")
        if start == -1 or end == -1:
            raise ValueError("В файле не найдены маркеры $$SOE / $$EOE")

        rows = []
        for line in content[start + 5:end].strip().splitlines():
            values = [float(value.strip()) for value in line.split(",")]
            if len(values) >= 7:
                rows.append(values[:7])

        if not rows:
            raise ValueError("В файле нет строк с координатами")

        data = np.asarray(rows, dtype=float)
        times = data[:, 0]
        positions = data[:, 1:4]
        velocities = data[:, 4:7]

        print(f"Успешно загружено! Диапазон JD: {times[0]:.6f} – {times[-1]:.6f}")

        test_index = len(times) // 2
        print(f"Позиция на JD {times[test_index]:.6f}:")
        print(f"  X = {positions[test_index, 0]:.12e} AU ({positions[test_index, 0] * AU_KM:.6f} км)")
        print(f"  Y = {positions[test_index, 1]:.12e} AU ({positions[test_index, 1] * AU_KM:.6f} км)")
        print(f"  Z = {positions[test_index, 2]:.12e} AU ({positions[test_index, 2] * AU_KM:.6f} км)")
        print(f"Скорость на JD {times[test_index]:.6f}:")
        print(f"  VX = {velocities[test_index, 0]:.12f} AU/day")
        print(f"  VY = {velocities[test_index, 1]:.12f} AU/day")
        print(f"  VZ = {velocities[test_index, 2]:.12f} AU/day")

    except Exception as e:
        print(f"Ошибка загрузки: {e}")


# Сохраняем старую функцию для обратной совместимости
def solve_direct_problem():
    """Алиас для обратной совместимости"""
    return run_simulation()



if __name__ == "__main__":

    # Специальные параметры проверки движения MESSENGER.
    # Они применяются только при непосредственном запуске main_simulation.py.

    TEST_START_JD = 2455646.83
    TEST_DURATION_HOURS = 20.0

    TEST_END_JD = TEST_START_JD + TEST_DURATION_HOURS / 24.0

    print("\n" + "=" * 65)
    print("ТЕСТОВАЯ ПРОВЕРКА ДВИЖЕНИЯ MESSENGER")
    print("=" * 65)
    print(f"Начальное время: JD {TEST_START_JD}")
    print(f"Конечное время:  JD {TEST_END_JD:.12f}")
    print(f"Продолжительность: {TEST_DURATION_HOURS} часов")
    print("Ожидаемое максимальное отклонение: около 1.7 км")
    print("=" * 65)

    results = run_simulation(
        start_jd=TEST_START_JD,
        end_jd=TEST_END_JD,
        dt_hours=0.002,
        compute_state_matrix_separately=True
    )

    test_messenger_orbit_file()

    if 'state_matrix' in results:
        print("ИНФОРМАЦИЯ О МАТРИЦЕ ПЕРЕХОДА:")

        state_matrix_data = results['state_matrix']

        if 'final_state_matrix' in state_matrix_data:
            Phi = state_matrix_data['final_state_matrix']

            Phi_rr = Phi[:3, :3]
            Phi_rv = Phi[:3, 3:]
            Phi_vr = Phi[3:, :3]
            Phi_vv = Phi[3:, 3:]

            print("\nPhi_rr = dr/dr0")
            print(Phi_rr)

            print("\nPhi_rv = dr/dv0")
            print(Phi_rv)

            print("\nPhi_vr = dv/dr0")
            print(Phi_vr)

            print("\nPhi_vv = dv/dv0")
            print(Phi_vv)
