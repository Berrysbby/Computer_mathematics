import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import erfa
from astropy.time import Time
from scipy.interpolate import CubicHermiteSpline

import main_simulation as dynamics


# ============================================================
# КОНСТАНТЫ
# ============================================================

C_KM = 299792.458  # скорость света, км/с

SPICE_EPOCH_JD = 2433282.5  # J1950
SPICE_EPOCH = datetime(1950, 1, 1, 0, 0, 0)

# 1 milliarcsecond в радианах
MAS_TO_RAD = np.deg2rad(1.0 / 3_600_000.0)

# Эпоха координат станций: JD 2453371.5
EOP_EPOCH_JD = 2453371.5

VALID_ANTENNA_TYPES = ('A-E', 'HEF', 'BWG', 'H-D')

# Глобальные данные
_eop = None
_earth_pos = None
_messenger_pos = None
_stations = None


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def resolve_file(filepath):
    """
    Ищет файл сначала относительно текущей рабочей директории,
    затем относительно папки, в которой находится light_time.py.
    """
    filepath = os.fspath(filepath)

    if os.path.isabs(filepath) and os.path.exists(filepath):
        return filepath

    if os.path.exists(filepath):
        return os.path.abspath(filepath)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(script_dir, filepath)

    if os.path.exists(script_path):
        return script_path

    raise FileNotFoundError(
        f"Файл не найден: {filepath}\n"
        f"Проверены пути:\n"
        f"  {os.path.abspath(filepath)}\n"
        f"  {script_path}"
    )


def seconds_to_jd_parts(seconds):
    """
    Переводит секунды от J1950 в двухчастную Julian Date.
    """
    days = float(seconds) / 86400.0
    whole_days = np.floor(days)

    jd1 = SPICE_EPOCH_JD + whole_days
    jd2 = days - whole_days

    return float(jd1), float(jd2)


def jd_parts_to_seconds(jd1, jd2):
    """
    Переводит двухчастную Julian Date в секунды от J1950.
    """
    return (
        (float(jd1) - SPICE_EPOCH_JD) + float(jd2)
    ) * 86400.0


def jd_to_j2000_seconds(jd1, jd2):
    """
    Переводит двухчастную Julian Date в секунды от J2000.
    """
    return (
        (float(jd1) - 2451545.0) + float(jd2)
    ) * 86400.0


def _jd_to_sec(jd):
    """Конвертирует JD в секунды TDB от J1950."""
    return (float(jd) - SPICE_EPOCH_JD) * 86400.0


# ============================================================
# ЗАГРУЗКА И ИНТЕРПОЛЯЦИЯ EOP
# ============================================================

def load_eop(filepath):
    """
    Загружает параметры ориентации Земли из eop2.txt.

    Формат строки:
        MJD_TAI PMX PMY TAI_UT1 DX DY

    Единицы:
        MJD       - дни, шкала TAI;
        PMX, PMY  - milliarcseconds;
        TAI-UT1   - milliseconds;
        DX, DY    - milliarcseconds.

    На выходе:
        PMX, PMY, DX, DY - радианы;
        TAI-UT1          - секунды.
    """
    filepath = resolve_file(filepath)
    rows = []

    with open(filepath, 'r', encoding='utf-8-sig') as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line or line.startswith('#'):
                continue

            # Поддерживаются разделители-пробелы и запятые.
            parts = re.split(r'[,\s]+', line)

            if len(parts) < 6:
                continue

            try:
                values = [float(value.replace('D', 'E')) for value in parts[:6]]
            except ValueError:
                # Заголовки и строки с количеством записей пропускаются.
                continue

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Некорректное числовое значение в {filepath}, "
                    f"строка {line_number}"
                )

            rows.append(values)

    if not rows:
        raise ValueError(
            f"В файле EOP {filepath} отсутствуют корректные данные"
        )

    data = np.asarray(rows, dtype=float)
    data = data[np.argsort(data[:, 0])]

    mjd = data[:, 0]

    if len(mjd) < 2:
        raise ValueError(
            "Для интерполяции EOP необходимо минимум две записи"
        )

    if np.any(np.diff(mjd) <= 0.0):
        raise ValueError(
            "Временные метки MJD в eop2.txt должны быть уникальными "
            "и строго возрастать"
        )

    eop = {
        'mjd_tai': mjd,
        'pmx': data[:, 1] * MAS_TO_RAD,
        'pmy': data[:, 2] * MAS_TO_RAD,
        'tai_ut1': data[:, 3] / 1000.0,
        'dx': data[:, 4] * MAS_TO_RAD,
        'dy': data[:, 5] * MAS_TO_RAD
    }

    print("\nЗагрузка параметров ориентации Земли (EOP):")
    print(f"Файл: {filepath}")
    print(f"Количество записей: {len(mjd)}")
    print(f"Диапазон MJD TAI: {mjd[0]:.6f} – {mjd[-1]:.6f}")

    return eop


def interpolate_eop(mjd_tai):
    """
    Линейно интерполирует параметры EOP для заданного MJD (TAI).
    Экстраполяция за пределы файла запрещена.
    """
    if _eop is None:
        raise RuntimeError(
            "Параметры EOP не загружены. "
            "Проверь вызов load_eop() в initialize_data()."
        )

    mjd_tai = float(mjd_tai)
    times = _eop['mjd_tai']

    # Небольшой допуск только на погрешность представления float.
    tolerance = 1e-10

    if (
        mjd_tai < times[0] - tolerance
        or mjd_tai > times[-1] + tolerance
    ):
        raise ValueError(
            f"MJD TAI {mjd_tai:.9f} находится вне диапазона EOP "
            f"[{times[0]:.9f}, {times[-1]:.9f}]. "
            f"Нужно расширить eop2.txt."
        )

    mjd_tai = min(max(mjd_tai, times[0]), times[-1])

    return {
        key: float(np.interp(mjd_tai, times, _eop[key]))
        for key in ('pmx', 'pmy', 'tai_ut1', 'dx', 'dy')
    }


# ============================================================
# ТРАЕКТОРИЯ MESSENGER
# ============================================================

def load_messenger_orbit_table(filepath):
    """
    Загружает рассчитанную траекторию MESSENGER из spacecraft_orbit.txt.

    Формат строк:
        JD (TDB), X, Y, Z (AU), VX, VY, VZ (AU/day).

    Возвращает функцию положения в км в барицентрической
    системе SSB. Для интерполяции используются координаты
    и скорости.
    """
    filepath = resolve_file(filepath)

    times_jd = []
    positions_km = []
    velocities_km_day = []
    in_block = False

    with open(filepath, 'r', encoding='utf-8-sig') as file:
        for line in file:
            line = line.strip()

            if '$$SOE' in line:
                in_block = True
                continue

            if '$$EOE' in line:
                break

            if not in_block or not line:
                continue

            parts = [part.strip() for part in line.split(',')]

            if len(parts) < 7:
                continue

            try:
                values = np.asarray(
                    [float(value) for value in parts[:7]],
                    dtype=float
                )
            except ValueError:
                continue

            if not np.all(np.isfinite(values)):
                continue

            times_jd.append(values[0])
            positions_km.append(values[1:4] * dynamics.AU_KM)
            velocities_km_day.append(values[4:7] * dynamics.AU_KM)

    times_jd = np.asarray(times_jd, dtype=float)
    positions_km = np.asarray(positions_km, dtype=float)
    velocities_km_day = np.asarray(velocities_km_day, dtype=float)

    if len(times_jd) < 2:
        raise ValueError(
            f"В файле {filepath} найдено недостаточно точек "
            f"траектории MESSENGER"
        )

    if np.any(np.diff(times_jd) <= 0.0):
        raise ValueError(
            "Временные метки spacecraft_orbit.txt должны "
            "строго возрастать"
        )

    position_spline = CubicHermiteSpline(
        times_jd,
        positions_km,
        velocities_km_day,
        axis=0
    )

    def position_at_tdb_seconds(t_sec):
        jd_tdb_1, jd_tdb_2 = seconds_to_jd_parts(t_sec)
        jd_tdb = jd_tdb_1 + jd_tdb_2

        if jd_tdb < times_jd[0] or jd_tdb > times_jd[-1]:
            raise ValueError(
                f"Время JD {jd_tdb:.12f} вне диапазона траектории "
                f"MESSENGER [{times_jd[0]:.12f}, {times_jd[-1]:.12f}]"
            )

        return np.asarray(position_spline(jd_tdb), dtype=float)

    print(
        f"Загружена траектория MESSENGER: {len(times_jd)} точек, "
        f"JD {times_jd[0]:.9f} – {times_jd[-1]:.9f}"
    )

    return position_at_tdb_seconds


# ============================================================
# НАЗЕМНЫЕ СТАНЦИИ DSS
# ============================================================

def load_stations_cmt(filepath):
    """
    Загружает координаты и скорости наземных станций DSS.

    Первые девять полей:
        номер, диаметр, тип антенны,
        X, Y, Z, VX, VY, VZ.

    Строки с дополнительными полями допускаются:
    для разбора используются первые девять полей.
    """
    filepath = resolve_file(filepath)
    stations = {}

    total_data_rows = 0
    parsed_rows = 0
    historical_rows = 0
    skipped_rows = 0

    with open(filepath, 'r', encoding='utf-8-sig') as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if not parts or not re.match(r'^\d+\*?$', parts[0]):
                continue

            total_data_rows += 1

            if len(parts) < 9:
                skipped_rows += 1
                print(
                    f"Предупреждение: строка {line_number} пропущена "
                    f"(ожидалось минимум 9 полей, получено {len(parts)})"
                )
                continue

            try:
                station_match = re.fullmatch(r'(\d+)(\*)?', parts[0])

                if station_match is None:
                    skipped_rows += 1
                    continue

                station_num = station_match.group(1)
                is_historical = station_match.group(2) == '*'

                diameter_str = parts[1].lower().replace('m', '')
                diameter = float(diameter_str)
                antenna_type = parts[2]

                if antenna_type not in VALID_ANTENNA_TYPES:
                    skipped_rows += 1
                    print(
                        f"Предупреждение: неизвестный тип антенны "
                        f"'{antenna_type}' в строке {line_number}"
                    )
                    continue

                values = np.asarray(
                    [float(value) for value in parts[3:9]],
                    dtype=float
                )

                if not np.all(np.isfinite(values)):
                    raise ValueError("координаты или скорости не являются числами")

                x, y, z = values[:3]
                vx, vy, vz = values[3:]

                position_m = np.array([x, y, z], dtype=float)
                position_km = position_m / 1000.0

                # В этом файле скорости далее трактуются как м/год.
                velocity_m_year = np.array([vx, vy, vz], dtype=float)

                station_data = {
                    'station_num': station_num,
                    'station_id': f'DSS-{station_num}',
                    'diameter_m': diameter,
                    'antenna_type': antenna_type,
                    'position_m': position_m,
                    'position_km': position_km,
                    'velocity_m_year': velocity_m_year,
                    'epoch_jd': EOP_EPOCH_JD,
                    'historical': is_historical
                }

                parsed_rows += 1

                if is_historical:
                    historical_rows += 1

                if station_num not in stations:
                    stations[station_num] = station_data
                elif (
                    stations[station_num]['historical']
                    and not is_historical
                ):
                    stations[station_num] = station_data

            except (ValueError, IndexError) as error:
                skipped_rows += 1
                print(
                    f"Предупреждение: ошибка разбора строки {line_number}: "
                    f"{error}"
                )

    stations_with_aliases = {}

    for station_num, station_data in stations.items():
        stations_with_aliases[station_num] = station_data
        stations_with_aliases[f'DSS-{station_num}'] = station_data

    print("\nЗагрузка наземных станций DSS:")
    print(f"Строк с данными станций: {total_data_rows}")
    print(f"Успешно разобрано строк: {parsed_rows}")
    print(f"Исторических записей (*): {historical_rows}")
    print(f"Пропущено строк: {skipped_rows}")
    print(f"Уникальных станций: {len(stations)}")

    print("\nСписок загруженных станций:")

    for station_num in sorted(stations, key=lambda value: int(value)):
        station = stations[station_num]

        print(
            f"{station['station_id']}: "
            f"{station['antenna_type']}, "
            f"{station['diameter_m']:.0f} м, "
            f"X={station['position_km'][0]:.6f} км, "
            f"Y={station['position_km'][1]:.6f} км, "
            f"Z={station['position_km'][2]:.6f} км, "
            f"historical={station['historical']}"
        )

    return stations_with_aliases


# ============================================================
# ПРЕОБРАЗОВАНИЕ КООРДИНАТ СТАНЦИИ
# ============================================================

def _get_station_vector_inertial(station_id, t_sec):
    """
    Возвращает положение DSN-станции в небесной системе координат.

    Вход:
        station_id - идентификатор станции;
        t_sec      - секунды TDB от J1950.

    Порядок:
        1. Получение TDB, TT и TAI.
        2. Интерполяция EOP по MJD (TAI).
        3. Вычисление UT1 = TAI - (TAI - UT1).
        4. Получение CIP X, Y по IAU 2006/2000A.
        5. Внесение поправок dX, dY.
        6. Построение C2T через ERFA.
        7. Транспонирование C2T для получения T2C.
        8. Учет скорости станции относительно эпохи координат.
        9. Преобразование координат станции в небесную систему.

    Важно:
        position_m задается в метрах;
        velocity_m_year трактуется как м/год.
    """
    station_key = str(station_id)

    if _stations is None or station_key not in _stations:
        raise KeyError(
            f"Станция {station_key} отсутствует в файле станций"
        )

    if _eop is None:
        raise RuntimeError(
            "Параметры EOP не загружены. "
            "Проверь initialize_data()."
        )

    station = _stations[station_key]

    # 1. Время TDB
    jd_tdb_1, jd_tdb_2 = seconds_to_jd_parts(t_sec)

    t_tdb = Time(
        jd_tdb_1,
        jd_tdb_2,
        format='jd',
        scale='tdb'
    )

    # 2. TDB -> TT и TAI
    t_tt = t_tdb.tt
    t_tai = t_tdb.tai

    tt1 = float(t_tt.jd1)
    tt2 = float(t_tt.jd2)

    tai1 = float(t_tai.jd1)
    tai2 = float(t_tai.jd2)

    # EOP-время задано в MJD TAI.
    mjd_tai = float(t_tai.mjd)

    # 3. Параметры ориентации Земли
    eop = interpolate_eop(mjd_tai)

    pmx = eop['pmx']
    pmy = eop['pmy']
    tai_ut1 = eop['tai_ut1']
    dx = eop['dx']
    dy = eop['dy']

    # 4. TAI -> UT1.
    # Разность TAI-UT1 дана в секундах.
    # Сдвигаем вторую часть JD, не складывая большие JD.
    ut1_1 = tai1
    ut1_2 = tai2 - tai_ut1 / 86400.0

    # 5. CIP X, Y по модели IAU 2006/2000A.
    cip_x, cip_y = erfa.xy06(tt1, tt2)

    # Поправки dX, dY из EOP уже переведены в радианы.
    cip_x = float(cip_x + dx)
    cip_y = float(cip_y + dy)

    # 6. Матрица C2T: небесная система -> земная.
    c2t = erfa.c2txy(
        tt1,
        tt2,
        ut1_1,
        ut1_2,
        cip_x,
        cip_y,
        pmx,
        pmy
    )

    # 7. Обратная матрица T2C.
    # Для ортогональной матрицы обратная матрица равна транспонированной.
    t2c = np.asarray(c2t, dtype=float).T

    # 8. Учет скорости станции.
    terrestrial_pos = station['position_m'].copy()
    velocity_m_year = station['velocity_m_year']

    jd_tdb = jd_tdb_1 + jd_tdb_2
    delta_years = (jd_tdb - station['epoch_jd']) / 365.25

    terrestrial_pos += velocity_m_year * delta_years

    # Метры -> километры.
    terrestrial_pos_km = terrestrial_pos / 1000.0

    # 9. Земная система -> небесная система.
    inertial_pos = t2c @ terrestrial_pos_km

    return inertial_pos


# ============================================================
# ИНИЦИАЛИЗАЦИЯ
# ============================================================

def initialize_data(
    spacecraft_file="spacecraft_orbit.txt",
    station_file="stations_19jul2013.txt",
    eop_file="eop2.txt"
):
    """
    Инициализирует SPICE, траекторию MESSENGER,
    станции DSS и параметры ориентации Земли.
    """
    global _earth_pos, _messenger_pos, _stations, _eop

    # Сначала загружаем EOP. Если файл отсутствует или некорректен,
    # программа завершится здесь, а не выдаст ошибку для каждой ODF-записи.
    _eop = load_eop(eop_file)

    # Загружаем SPICE-ядра через существующий модуль динамики.
    dynamics.load_spice_kernels()

    def earth_position(t_sec):
        jd_tdb_1, jd_tdb_2 = seconds_to_jd_parts(t_sec)
        jd_tdb = jd_tdb_1 + jd_tdb_2

        earth_position_au, _earth_velocity_au_day, _ = (
            dynamics.get_spice_state("399", jd_tdb)
        )

        return np.asarray(
            earth_position_au,
            dtype=float
        ) * dynamics.AU_KM

    _earth_pos = earth_position
    _messenger_pos = load_messenger_orbit_table(spacecraft_file)
    _stations = load_stations_cmt(station_file)

    print(
        "\nПоложение Земли загружается из SPICE "
        "(NAIF ID 399, SSB/J2000)."
    )
    print("Загрузка данных станций завершена.")
    print(f"EOP загружен: {_eop is not None}")
    print(f"Записей EOP: {len(_eop['mjd_tai'])}")


def get_station_vector(station_id, t_sec):
    """
    Возвращает положение станции относительно SSB.
    """
    r_c_e = _earth_pos(t_sec)
    r_e_3 = _get_station_vector_inertial(station_id, t_sec)

    return r_c_e + r_e_3


def get_spacecraft_vector(t_sec):
    """
    Возвращает вектор MESSENGER относительно SSB.
    """
    return _messenger_pos(t_sec)


# ============================================================
# РЕШАТЕЛЬ LIGHT-TIME
# ============================================================

class LightTimeSolver:
    def __init__(self):
        self.c = C_KM
        self.mu_sun = 1.3271244004193938e11  # км^3/с^2

    def utc_to_tdb(self, time_utc):
        """
        UTC -> TAI -> TT -> TDB.

        Внутреннее представление:
        секунды от J1950.
        """
        time_dt = SPICE_EPOCH + timedelta(seconds=float(time_utc))

        year = time_dt.year
        month = time_dt.month
        day = time_dt.day

        fd = (
            time_dt.hour * 3600
            + time_dt.minute * 60
            + time_dt.second
            + time_dt.microsecond / 1e6
        ) / 86400.0

        # UTC -> TAI
        delta_tai = erfa.dat(year, month, day, fd)
        time_tai = float(time_utc) + delta_tai

        # TAI -> TT
        time_tt = time_tai + 32.184

        jd_tt_1, jd_tt_2 = seconds_to_jd_parts(time_tt)

        # TT -> TDB
        t_tt = Time(
            jd_tt_1,
            jd_tt_2,
            format='jd',
            scale='tt'
        )

        t_tdb = t_tt.tdb

        return jd_parts_to_seconds(t_tdb.jd1, t_tdb.jd2)

    def tdb_to_utc(self, time_tdb):
        """
        TDB -> TT -> TAI -> UTC.

        Внутреннее представление:
        секунды от J1950.
        """
        jd_tdb_1, jd_tdb_2 = seconds_to_jd_parts(time_tdb)

        t_tdb = Time(
            jd_tdb_1,
            jd_tdb_2,
            format='jd',
            scale='tdb'
        )

        t_tt = t_tdb.tt

        # TT -> TAI
        tai1, tai2 = erfa.tttai(
            float(t_tt.jd1),
            float(t_tt.jd2)
        )

        # TAI -> UTC
        utc1, utc2 = erfa.taiutc(tai1, tai2)

        return jd_parts_to_seconds(utc1, utc2)

    def _compute_shapiro_correction(self, r1, r2):
        r1_norm = np.linalg.norm(r1)
        r2_norm = np.linalg.norm(r2)
        r12 = np.linalg.norm(r2 - r1)

        if r12 > 0.0 and r1_norm > 0.0 and r2_norm > 0.0:
            numerator = r1_norm + r2_norm + r12
            denominator = r1_norm + r2_norm - r12

            if denominator > 0.0:
                return (
                    2.0 * self.mu_sun / (self.c ** 3)
                ) * np.log(numerator / denominator)

        return 0.0

    def compute_one_way_light_time(
        self,
        t3_utc,
        station_id,
        max_iter=20,
        tol=1e-12
    ):
        """
        Расчет времени распространения сигнала станция -> КА.
        """
        t3_tdb = self.utc_to_tdb(t3_utc)
        t2_guess = t3_tdb

        tau = 0.0
        rho = 0.0

        for _ in range(max_iter):
            r3_c = get_station_vector(station_id, t3_tdb)
            r2_c = get_spacecraft_vector(t2_guess)

            rho = np.linalg.norm(r2_c - r3_c)
            tau_new = rho / self.c

            tau_new += self._compute_shapiro_correction(
                r2_c,
                r3_c
            )

            t2_new = t3_tdb - tau_new

            if abs(t2_new - t2_guess) < tol:
                t2_guess = t2_new
                tau = tau_new
                break

            t2_guess = t2_new
            tau = tau_new

        return t2_guess, t3_tdb, tau, rho

    def compute_two_way_light_time(
        self,
        t3_utc,
        station_id,
        max_iter=20,
        tol=1e-12
    ):
        """
        Расчет двухстороннего времени:
        станция -> MESSENGER -> станция.
        """
        t2_tdb, t3_tdb, tau_down, _ = (
            self.compute_one_way_light_time(
                t3_utc,
                station_id,
                max_iter,
                tol
            )
        )

        t1_guess = t2_tdb
        r2_c = get_spacecraft_vector(t2_tdb)

        tau_up = 0.0

        for _ in range(max_iter):
            r1_c = get_station_vector(station_id, t1_guess)

            rho_up = np.linalg.norm(r2_c - r1_c)
            tau_new = rho_up / self.c

            tau_new += self._compute_shapiro_correction(
                r1_c,
                r2_c
            )

            t1_new = t2_tdb - tau_new

            if abs(t1_new - t1_guess) < tol:
                t1_guess = t1_new
                tau_up = tau_new
                break

            t1_guess = t1_new
            tau_up = tau_new

        return t1_guess, t2_tdb, t3_tdb, tau_up, tau_down


# ============================================================
# ПРОВЕРКА ПРЕОБРАЗОВАНИЙ ВРЕМЕНИ
# ============================================================

def check_time_conversions(solver, time_utc):
    """
    Проверяет UTC -> TAI -> TT -> TDB -> UTC.
    """
    print("\n" + "=" * 65)
    print("ПРОВЕРКА ПРЕОБРАЗОВАНИЙ ВРЕМЕННЫХ ШКАЛ")
    print("=" * 65)

    def format_time(seconds):
        dt = SPICE_EPOCH + timedelta(seconds=float(seconds))
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")

    utc1, utc2 = seconds_to_jd_parts(time_utc)

    # UTC -> TAI -> TT
    tai1, tai2 = erfa.utctai(utc1, utc2)
    tt1, tt2 = erfa.taitt(tai1, tai2)

    time_tai = jd_parts_to_seconds(tai1, tai2)
    time_tt = jd_parts_to_seconds(tt1, tt2)

    print("\n1. Исходное время:")
    print(f"UTC: {format_time(time_utc)}")

    print("\n2. Преобразование UTC -> TAI:")
    print(f"TAI: {format_time(time_tai)}")
    print(f"TAI - UTC: {time_tai - time_utc:.9f} с")

    print("\n3. Преобразование TAI -> TT:")
    print(f"TT: {format_time(time_tt)}")
    print(f"TT - TAI: {time_tt - time_tai:.9f} с")

    print("\n4. Проверка двухчастной Julian Date:")
    print(f"UTC JD: {utc1:.1f} + {utc2:.15f}")
    print(f"TAI JD: {tai1:.1f} + {tai2:.15f}")
    print(f"TT JD:  {tt1:.1f} + {tt2:.15f}")

    time_tdb = solver.utc_to_tdb(time_utc)

    print("\n5. Преобразование TT -> TDB через Astropy:")
    print(f"TDB: {format_time(time_tdb)}")
    print(f"TDB - TT: {time_tdb - time_tt:.9f} с")

    time_utc_back = solver.tdb_to_utc(time_tdb)

    print("\n6. Обратное преобразование TDB -> UTC:")
    print(f"UTC восстановленное: {format_time(time_utc_back)}")

    error_utc = time_utc_back - time_utc

    print("\n7. Результаты проверки:")
    print(f"Ошибка UTC -> TDB -> UTC: {error_utc:.12e} с")
    print(f"Ошибка в наносекундах: {error_utc * 1e9:.6f} нс")

    if abs(error_utc) < 1e-6:
        print("Результат: ОБРАТНОЕ ПРЕОБРАЗОВАНИЕ ПРОЙДЕНО")
    else:
        print("Результат: ОБНАРУЖЕНО РАСХОЖДЕНИЕ")

    if abs((time_tt - time_tai) - 32.184) < 1e-7:
        print("Проверка TT - TAI: ПРОЙДЕНА")
    else:
        print("Проверка TT - TAI: ОШИБКА")

    if abs((time_tai - time_utc) - 35.0) < 1e-6:
        print("Проверка TAI - UTC для 2015 года: ПРОЙДЕНА")
    else:
        print("Проверка TAI - UTC для 2015 года: ОШИБКА")

    print("=" * 65 + "\n")


# ============================================================
# ОБРАБОТКА ODF
# ============================================================

def extract_station_id_from_odf(row):
    station_str = str(row['receiving_station_id']).strip()

    if station_str.startswith('DSS-'):
        return station_str

    if station_str.isdigit():
        return f"DSS-{station_str}"

    return None


def solve_light_time_for_odf(
    odf_csv_path='odf_data.csv',
    output_csv='light_time_results.csv'
):
    initialize_data(
        spacecraft_file="spacecraft_orbit.txt",
        station_file="stations_19jul2013.txt",
        eop_file="eop2.txt"
    )

    solver = LightTimeSolver()

    try:
        odf_csv_path = resolve_file(odf_csv_path)
        output_csv = os.path.abspath(output_csv)

        df = pd.read_csv(odf_csv_path)

        if 'record_time' in df.columns:
            df['record_time'] = pd.to_datetime(
                df['record_time'],
                errors='coerce'
            )
        else:
            time_cols = [
                col for col in df.columns
                if 'time' in col.lower() or 'date' in col.lower()
            ]

            if not time_cols:
                raise ValueError("Не найдена колонка с временем")

            df['record_time'] = pd.to_datetime(
                df[time_cols[0]],
                errors='coerce'
            )

        if df['record_time'].isna().any():
            bad_count = int(df['record_time'].isna().sum())
            raise ValueError(
                f"В ODF найдено записей с некорректным временем: {bad_count}"
            )

        def datetime_to_seconds(dt):
            return (dt.to_pydatetime() - SPICE_EPOCH).total_seconds()

        df['t3_utc_seconds'] = df['record_time'].apply(
            datetime_to_seconds
        )

        if len(df) > 0:
            check_time_conversions(
                solver,
                df['t3_utc_seconds'].iloc[0]
            )

        # До основного расчета проверяем, покрывает ли EOP
        # весь интервал наблюдений.
        first_utc = df['t3_utc_seconds'].min()
        last_utc = df['t3_utc_seconds'].max()

        first_tdb = solver.utc_to_tdb(first_utc)
        last_tdb = solver.utc_to_tdb(last_utc)

        first_tai = Time(
            *seconds_to_jd_parts(first_tdb),
            format='jd',
            scale='tdb'
        ).tai

        last_tai = Time(
            *seconds_to_jd_parts(last_tdb),
            format='jd',
            scale='tdb'
        ).tai

        first_mjd_tai = float(first_tai.mjd)
        last_mjd_tai = float(last_tai.mjd)

        print("\nПроверка покрытия EOP:")
        print(
            f"Наблюдения MJD TAI: "
            f"{first_mjd_tai:.9f} – {last_mjd_tai:.9f}"
        )
        print(
            f"Файл EOP: "
            f"{_eop['mjd_tai'][0]:.9f} – {_eop['mjd_tai'][-1]:.9f}"
        )

        if (
            first_mjd_tai < _eop['mjd_tai'][0]
            or last_mjd_tai > _eop['mjd_tai'][-1]
        ):
            raise ValueError(
                "Файл eop2.txt не покрывает весь интервал наблюдений. "
                "Расширь диапазон EOP."
            )

    except Exception as error:
        print(f"Ошибка подготовки данных: {error}")
        return None

    df['station_id'] = df.apply(
        extract_station_id_from_odf,
        axis=1
    )

    results = []
    total_records = len(df)
    processed_records = 0
    failed_records = 0

    for idx, row in df.iterrows():
        t3_utc = float(row['t3_utc_seconds'])
        station_id = row['station_id']

        try:
            if station_id is None:
                raise ValueError(
                    "Не удалось определить идентификатор станции из ODF"
                )

            t1_tdb, t2_tdb, t3_tdb, tau_up, tau_down = (
                solver.compute_two_way_light_time(
                    t3_utc,
                    station_id,
                    max_iter=15,
                    tol=1e-12
                )
            )

            t1_utc = solver.tdb_to_utc(t1_tdb)
            t2_utc = solver.tdb_to_utc(t2_tdb)

            results.append({
                'record_index': idx,
                'station_id': station_id,
                't3_utc_seconds': t3_utc,
                't1_tdb_seconds': t1_tdb,
                't1_utc_seconds': t1_utc,
                't2_tdb_seconds': t2_tdb,
                't2_utc_seconds': t2_utc,
                't3_tdb_seconds': t3_tdb,
                'tau_up_seconds': tau_up,
                'tau_down_seconds': tau_down,
                'total_light_time_seconds': tau_up + tau_down,
                'range_uplink_km': tau_up * C_KM,
                'range_downlink_km': tau_down * C_KM
            })

            processed_records += 1

        except Exception as error:
            failed_records += 1
            print(
                f"Ошибка для записи {idx} "
                f"(станция {station_id}, время {t3_utc}): {error}"
            )

    if not results:
        print("\nНет результатов для сохранения.")
        print(f"Всего записей: {total_records}")
        print(f"Не удалось обработать: {failed_records}")
        return None

    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('t3_utc_seconds')
    df_results.to_csv(output_csv, index=False)

    print("\nИТОГИ РАСЧЕТА:")
    print(f"Всего записей в ODF: {total_records}")
    print(f"Успешно обработано: {processed_records}")
    print(f"Не удалось обработать: {failed_records}")
    print(f"Результаты сохранены в: {output_csv}")

    first = df_results.iloc[0]

    print("\nПРИМЕР ПЕРВОЙ ЗАПИСИ:")
    print(f"Станция: {first['station_id']}")
    print(f"Uplink время: {first['tau_up_seconds']:.6f} с")
    print(f"Downlink время: {first['tau_down_seconds']:.6f} с")
    print(
        f"Общее время: "
        f"{first['total_light_time_seconds']:.6f} с"
    )
    print(
        f"Расстояние uplink: "
        f"{first['range_uplink_km']:.3f} км"
    )
    print(
        f"Расстояние downlink: "
        f"{first['range_downlink_km']:.3f} км"
    )

    return df_results


# ============================================================
# MAIN
# ============================================================

def main():
    odf_csv = "odf_data.csv"
    output_csv = "light_time_results.csv"

    try:
        resolved_odf = resolve_file(odf_csv)
    except FileNotFoundError as error:
        print(f"\n{error}")
        return

    print(f"ODF файл: {resolved_odf}")
    print(f"Выходной файл: {os.path.abspath(output_csv)}")

    results = solve_light_time_for_odf(
        odf_csv_path=resolved_odf,
        output_csv=output_csv
    )

    if results is not None:
        print("\nРасчеты успешно завершены.")
    else:
        print("\nНе удалось выполнить расчеты.")


if __name__ == "__main__":
    main()
