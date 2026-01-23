import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt

class RangeComputation:
    def __init__(self, 
                 light_time_results='light_time_results.csv', 
                 ramp_tables='ramp_tables.csv', 
                 odf_data='odf_data.csv'):
        
        self.C = 299792.458 * 1000  
        self.SPICE_EPOCH = datetime(1950, 1, 1)
        
        self.df_light = pd.read_csv(light_time_results)
        self.df_ramps = pd.read_csv(ramp_tables)
        self.df_odf = pd.read_csv(odf_data)

        self.F_COEFFICIENT = 221 / 2 * 749 
        self.ru_to_m = 0.142

        self._prepare_data()
        
    def _prepare_data(self):    
        self.df_light['station_id_num'] = self.df_light['station_id'].str.extract(r'DSS-(\d+)')[0].astype(int)
        self.df_light['t1_datetime'] = self.df_light['t1_utc_seconds'].apply(
            lambda x: self.SPICE_EPOCH + timedelta(seconds=x))
        self.df_light['t3_datetime'] = self.df_light['t3_utc_seconds'].apply(
            lambda x: self.SPICE_EPOCH + timedelta(seconds=x))
        
        self.station_ramp_data = {}
        
        for station_id in self.df_ramps['station_id'].unique():
            df_station = self.df_ramps[self.df_ramps['station_id'] == station_id].copy()
            df_station = df_station.sort_values('ramp_start_time')
            
            self.station_ramp_data[station_id] = df_station

        odf_dict = {row['time_tag_seconds']: row for _, row in self.df_odf.iterrows()}
        self.df_light['odf_data'] = self.df_light['t3_utc_seconds'].map(odf_dict)
    
    def get_conversion_factor_F(self, freq_hz):
        return self.F_COEFFICIENT * freq_hz
    
    def get_code_length_M(self, n_component):
        return 2 ** (n_component + 6)
    
    def get_ramp_segments_for_interval(self, t_start, t_end, station_id):
        if station_id not in self.station_ramp_data:
            return []
        
        df_station = self.station_ramp_data[station_id]
        segments = []
        
        for idx, row in df_station.iterrows():
            ramp_start = row['ramp_start_time']
            ramp_end = row['ramp_end_time']

            if not (ramp_end < t_start or ramp_start > t_end):
                overlap_start = max(t_start, ramp_start)
                overlap_end = min(t_end, ramp_end)
                
                if overlap_start < overlap_end:
                    segments.append({
                        'ramp_start': ramp_start,
                        'ramp_end': ramp_end,
                        'overlap_start': overlap_start,
                        'overlap_end': overlap_end,
                        'f_start': row['ramp_start_freq'],
                        'ramp_rate': row['ramp_rate']
                    })
        
        return segments
    
    def freq_0(self, t, station_id):
        
        df_station = self.station_ramp_data[station_id]
        
        for _, row in df_station.iterrows():
            ramp_start = row['ramp_start_time']
            ramp_end = row['ramp_end_time']
            
            if ramp_start <= t < ramp_end:
                f_start = row['ramp_start_freq']
                ramp_rate = row['ramp_rate']
                return f_start + ramp_rate * (t - ramp_start)
    
    def calculate_integral_analytical(self, t_start, t_end, station_id):
        if station_id not in self.station_ramp_data:
            return 0.0, 0.0
        
        segments = self.get_ramp_segments_for_interval(t_start, t_end, station_id)
        
        if not segments:
            df_station = self.station_ramp_data[station_id]
            if t_start < df_station['ramp_start_time'].min():
                freq = df_station.iloc[0]['ramp_start_freq']
            else:
                last_row = df_station.iloc[-1]
                freq = last_row['ramp_start_freq'] + last_row['ramp_rate'] * (t_start - last_row['ramp_start_time'])
            
            F = self.get_conversion_factor_F(freq)
            integral = F * (t_end - t_start)
            return integral, 0.0
        
        total_integral = 0.0
        
        for seg in segments:
            ramp_rate = seg['ramp_rate']
            
            freq_integral = (self.freq_0(t_start, station_id) + ramp_rate * (t_end - t_start) / 2) * (t_end - t_start)
            F_coef = self.F_COEFFICIENT
            segment_integral = F_coef * freq_integral
            
            total_integral += segment_integral
        
        return total_integral, 0.0 
    
    def calculate_range_single(self, light_idx):
        try:
            light_row = self.df_light.iloc[light_idx]
            station_id = light_row['station_id_num']
            
            t1 = light_row['t1_utc_seconds']  # Передача
            t3 = light_row['t3_utc_seconds']  # Прием
            light_time = light_row['total_light_time_seconds']  # ρ
            
            # ODF данные
            odf_data = light_row['odf_data']
            if odf_data is None:
                return None

            n_component = odf_data.get('item_15', 20)
            observed_range = odf_data.get('full_observable', 0)
            ref_freq_hz = odf_data.get('full_ref_freq', 0) * 1e6

            M = self.get_code_length_M(n_component)

            # Вычисляем интеграл
            integral, error = self.calculate_integral_analytical(t1, t3, station_id)

            computed_range = integral % M

            difference = computed_range - observed_range

            result = {
                # Идентификация
                'light_index': light_idx,
                'station_id': station_id,
                
                # Времена
                't1_seconds': t1,
                't3_seconds': t3,
                'light_time_seconds': light_time,
                
                # Дальности
                'computed_range_ru': computed_range,
                'observed_range_ru': observed_range,
                'difference_ru': difference,
                'computed_range_m': computed_range * self.ru_to_m,
                'observed_range_m': observed_range * self.ru_to_m,
                'difference_m': difference * self.ru_to_m,
            }
            
            return result
            
        except Exception as e:
            print(f"Ошибка в calculate_range_single для записи {light_idx}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def calculate_range_all(self, output_file='range_results.csv'):
        results = []
    
        for idx in range(len(self.df_light)):
            try:
                result = self.calculate_range_single(idx)
                
                if result is not None:
                    results.append(result)
                        
            except Exception as e:
                print(f"Ошибка записи {idx}: {e}")
                continue

        if results:
            df_results = pd.DataFrame(results)
            df_results.to_csv(output_file, index=False)
            
            print(f"\nРезультаты сохранены в {output_file}")
            print(f"Успешно обработано: {len(df_results)} записей")
            
            if len(df_results) < len(self.df_light):
                print(f"  Пропущено: {len(self.df_light) - len(df_results)} записей")
            
            # Анализ результатов
            self._analyze_results(df_results)
            
            return df_results
        else:
            print("\nНет результатов для сохранения")
            return None

    def _analyze_results(self, df_results):
        if len(df_results) == 0:
            print("\nНет данных для анализа")
            return
            
        diff_ru = df_results['difference_ru']
        diff_stats = diff_ru.describe()

        print(f"\nРАЗНОСТИ (вычисл. - наблюд.):")
        print(f"  Среднее: {diff_stats['mean']:.6f} range units")
        print(f"  Std: {diff_stats['std']:.6f}")
        print(f"  Min: {diff_stats['min']:.6f}")
        print(f"  Max: {diff_stats['max']:.6f}")

        print("\n")
        print(f"  Среднее: {self.ru_to_m * diff_stats['mean']:.6f} meters")
        print(f"  Std: {self.ru_to_m * diff_stats['std']:.6f}")
        print(f"  Min: {self.ru_to_m * diff_stats['min']:.6f}")
        print(f"  Max: {self.ru_to_m * diff_stats['max']:.6f}")

def main():
    try:
        computer = RangeComputation(
            light_time_results='light_time_results.csv',
            ramp_tables='ramp_tables.csv',
            odf_data='odf_data.csv'
        )
        
        df_results= computer.calculate_range_all(output_file='range_results.csv')
   
    except FileNotFoundError as e:
        print(f"Ошибка: файл не найден - {e}")
    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()