"""
utils/basic.py
专门用于内存数据处理的基础操作类
[并行优化版]：支持多进程并行处理
"""
import sys
import os
import re
import datetime
import pandas as pd
import numpy as np
from multiprocessing import Pool, cpu_count
from functools import partial


class MemoryBasicOperation:
    """专门用于内存数据处理的基础操作类"""

    def __init__(self, data_path, cur_date, server_filter, columns, features, label_hours=7*24,num_cores=None):
        """
        初始化内存数据处理
        :param data_path: 数据目录路径
        :param cur_date: 当前处理时间
        :param server_filter: 服务器过滤列表
        :param columns: 需要的列
        :param features: 特征列表
        :param label_hours: 用于定义“未来多少小时内算故障”
        """
        self.data_path = data_path
        self.cur_date = cur_date
        self.server_filter = server_filter
        self.columns = columns
        self.features = features
        self.label_hours = label_hours
        # 并行处理的CPU核心数
        if num_cores is not None:
            self.num_cores = num_cores
        else:
            import multiprocessing
            system_cores = multiprocessing.cpu_count()
            # 留2个核心给系统，但不超过16
            self.num_cores = max(1, min(system_cores - 2, 16))
        
        print(f"MemoryBasicOperation 使用 {self.num_cores} 个CPU核心")

        # 加载静态数据
        inventory_path = os.path.join(data_path, "inventory.csv")
        if os.path.exists(inventory_path):
            self.inventory_df = pd.read_csv(inventory_path)
        else:
            self.inventory_df = pd.DataFrame()

        # 加载并标准化故障工单
        self.failure_df = self._load_failure_data()

        # 加载 mcelog 数据（不立即加载，改为按需读取）
        self.mcelog_path = os.path.join(data_path, "mcelog.csv")
        
        # 预先计算mcelog的偏移量索引（如果文件存在）
        self.mcelog_index = None
        self._build_mcelog_index()
        
        # 并行处理的CPU核心数（留2个核心给系统）
        self.num_cores = max(1, cpu_count() - 2)
        print(f"并行处理核心数: {self.num_cores}")

    def _build_mcelog_index(self):
        """构建mcelog的时间索引，用于快速查询（不加载全部数据）"""
        if not os.path.exists(self.mcelog_path):
            print("警告：找不到 mcelog.csv 文件")
            return
        
        try:
            # 只读取必要列来构建索引
            df_sample = pd.read_csv(self.mcelog_path, nrows=1000)
            needed_cols = ['error_time', 'sid']
            if 'error_type' in df_sample.columns:
                needed_cols.append('error_type')
            
            # 分块读取并构建索引
            chunks = []
            chunk_size = 50000
            for chunk in pd.read_csv(self.mcelog_path, chunksize=chunk_size, usecols=needed_cols):
                # 过滤错误类型
                if 'error_type' in chunk.columns:
                    chunk = chunk[chunk['error_type'] < 3]
                # 标准化时间
                chunk['error_time_norm'] = self._normalize_year_to_2018_vectorized(chunk['error_time'])
                chunk['datetime'] = pd.to_datetime(chunk['error_time_norm'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                chunk['offset'] = self._vectorized_offset_all_time(chunk['error_time_norm'])
                # 过滤服务器
                if self.server_filter:
                    chunk = chunk[chunk['sid'].isin(self.server_filter)]
                chunks.append(chunk[['sid', 'datetime', 'offset', 'error_type']])
            
            if chunks:
                self.mcelog_index = pd.concat(chunks, ignore_index=True)
                print(f"mcelog索引构建完成，共 {len(self.mcelog_index)} 条记录")
            else:
                self.mcelog_index = pd.DataFrame()
                
        except Exception as e:
            print(f"构建mcelog索引失败：{e}")
            self.mcelog_index = pd.DataFrame()

    def _normalize_year_to_2018_vectorized(self, series):
        """向量化版本：将任意时间字符串的年份替换为 2018"""
        if series.empty:
            return series
            
        str_series = series.astype(str)
        extracted = str_series.str.extract(
            r'(\d+)[^\d]+(\d+)[^\d]+(\d+)\s+(\d+):(\d+):(\d+)',
            expand=True
        )
        
        if extracted.dropna().empty:
            return pd.Series(["2018-01-01 00:00:00"] * len(series), index=series.index)

        for col in [1, 2, 3, 4, 5]:
            extracted[col] = extracted[col].astype(int).astype(str).str.zfill(2)
        
        result = "2018-" + extracted[1] + "-" + extracted[2] + " " + \
                 extracted[3] + ":" + extracted[4] + ":" + extracted[5]
        result = result.fillna("2018-01-01 00:00:00")
        return result

    def _load_failure_data(self):
        """加载故障工单，并标准化时间为 2018 年"""
        ticket_path = os.path.join(self.data_path, "trouble_tickets.csv")
        if not os.path.exists(ticket_path):
            return pd.DataFrame(columns=['sid', 'failure_type', 'failed_time'])

        try:
            df = pd.read_csv(ticket_path)
            if 'failed_time' in df.columns and 'sid' in df.columns:
                df['failed_time_norm'] = self._normalize_year_to_2018_vectorized(df['failed_time'])
                df['failed_datetime'] = pd.to_datetime(
                    df['failed_time_norm'], 
                    format='%Y-%m-%d %H:%M:%S',
                    errors='coerce'
                )
                # 保留所有故障类型（1,2,3）
                df = df.dropna(subset=['failed_datetime'])
                return df
        except Exception as e:
            print(f"加载故障工单失败：{e}")
        
        return pd.DataFrame(columns=['sid', 'failure_type', 'failed_time'])

    def _vectorized_offset_all_time(self, time_series):
        """向量化版本：时间字符串转为偏移秒"""
        s = time_series.astype(str)
        parts = s.str.extract(r'(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})')
        
        if parts.dropna().empty:
            return pd.Series(0, index=time_series.index, dtype=int)

        months = parts[1].astype(int)
        days = parts[2].astype(int)
        hours = parts[3].astype(int)
        minutes = parts[4].astype(int)
        seconds = parts[5].astype(int)

        month_days = (months - 1) * 30
        day_offset = month_days + (days - 2)
        day_offset = day_offset.where(day_offset >= 0, -1)

        offset = (day_offset * 24 * 3600 + hours * 3600 + minutes * 60 + seconds)
        return offset.astype(int)

    def read_memory_data_parallel(self, window_minutes=5):
        """并行读取指定时间窗口的内存错误数据"""
        if self.mcelog_index is None or self.mcelog_index.empty:
            return pd.DataFrame(), self.cur_date + datetime.timedelta(minutes=window_minutes)

        try:
            current_offset = self._single_offset_all_time(self.cur_date.strftime('%Y-%m-%d %H:%M:%S'))
            start_offset = current_offset
            end_offset = current_offset + window_minutes * 60

            # 使用索引快速筛选
            mask = (self.mcelog_index['offset'] >= start_offset) & \
                   (self.mcelog_index['offset'] < end_offset)
            window_df = self.mcelog_index[mask].copy()

            next_time = self.cur_date + datetime.timedelta(minutes=window_minutes)
            return window_df, next_time

        except Exception as e:
            print(f"读取数据错误：{e}")
            next_time = self.cur_date + datetime.timedelta(minutes=window_minutes)
            return pd.DataFrame(), next_time

    def _single_offset_all_time(self, time_str):
        """单个时间字符串转偏移量"""
        try:
            match = re.match(r'(\d+)-(\d+)-(\d+) (\d+):(\d+):(\d+)', str(time_str))
            if not match:
                return 0
            year, month, day, hour, minute, second = match.groups()
            month_days = (int(month) - 1) * 30
            day_offset = month_days + (int(day) - 2)
            offset = (day_offset * 24 * 3600 + int(hour) * 3600 + 
                     int(minute) * 60 + int(second))
            return offset if day_offset >= 0 else -1
        except Exception:
            return 0

    def generate_memory_features_parallel(self, df, window_seconds=300, current_time=None):
        """并行生成内存错误特征"""
        if df.empty:
            return self._get_empty_features_df()

        # 获取所有服务器列表
        servers = df['sid'].unique()
        
        if len(servers) == 0:
            return self._get_empty_features_df()
        
        # 使用进程池并行处理每个服务器的特征
        with Pool(processes=self.num_cores) as pool:
            # 创建部分函数，固定参数
            func = partial(
                self._generate_single_server_features_parallel,
                window_seconds=window_seconds,
                current_time=current_time,
                all_data=df  # 传递完整数据，每个进程会自己过滤
            )
            # 并行处理
            results = pool.map(func, servers)
        
        # 过滤掉None结果
        features_list = [r for r in results if r is not None]
        
        if features_list:
            features_df = pd.concat(features_list, ignore_index=True)
        else:
            features_df = self._get_empty_features_df()
        
        return features_df

    def _generate_single_server_features_parallel(self, sid, window_seconds, current_time, all_data):
        """为单个服务器生成特征（在独立进程中运行）"""
        # 过滤该服务器的数据
        server_df = all_data[all_data['sid'] == sid].copy()
        
        if server_df.empty:
            return None

        # 获取最新时间
        if 'datetime' in server_df.columns:
            latest_time = server_df['datetime'].max()
            month_start = latest_time - datetime.timedelta(days=30)
            month_data = server_df[server_df['datetime'] >= month_start].copy()
            if month_data.empty:
                month_data = server_df.copy()
        else:
            month_data = server_df.copy()
            latest_time = current_time if current_time else self.cur_date

        # 生成各类特征
        counter_features = self._generate_counter_features(month_data, latest_time, window_seconds)
        component_features = self._generate_component_features(month_data, latest_time)
        statistical_features = self._generate_statistical_features(month_data, latest_time, window_seconds)

        ts = current_time if current_time is not None else self.cur_date

        features = {
            'timestamp': ts.strftime('%Y-%m-%d %H:%M:%S'),
            'sid': sid
        }
        features.update(counter_features)
        features.update(component_features)
        features.update(statistical_features)

        return pd.DataFrame([features])

    def _get_empty_features_df(self):
        """创建空的特征数据框"""
        base_columns = ['timestamp', 'sid']
        counter_features = ['counter', 'mtbe', 'read', 'scrub', 'soft', 'hard']
        component_features = [
            'socket_error', 'channel_error', 'bank_error', 'row_error',
            'column_error', 'cell_error', 'random_error'
        ]
        statistical_features = []
        for level in ['socket', 'channel', 'bank', 'row', 'col', 'cell']:
            for stat in ['count', 'mean', 'median', 'std']:
                statistical_features.append('{}_{}'.format(level, stat))

        all_features = (
            base_columns + 
            ['5min_{}'.format(f) for f in counter_features] +
            ['5min_{}'.format(f) for f in component_features] +
            ['5min_{}'.format(f) for f in statistical_features]
        )
        
        return pd.DataFrame(columns=all_features)

    def _generate_counter_features(self, month_data, latest_time, window_seconds):
        """生成计数器特征"""
        window_start = latest_time - datetime.timedelta(seconds=window_seconds)
        
        if 'datetime' in month_data.columns:
            window_data = month_data[month_data['datetime'] >= window_start].copy()
        else:
            window_data = month_data.copy()

        if window_data.empty:
            return {
                '5min_counter': 0, '5min_mtbe': 0, '5min_read': 0,
                '5min_scrub': 0, '5min_soft': 0, '5min_hard': 0
            }

        total_count = len(window_data)
        
        read_errors = 0
        scrub_errors = 0
        if 'error_type' in window_data.columns:
            read_errors = int((window_data['error_type'] == 1).sum())
            scrub_errors = int((window_data['error_type'] == 2).sum())

        soft_errors = int(total_count * 0.7)
        hard_errors = int(total_count * 0.3)

        mtbe = 0
        if 'datetime' in window_data.columns and len(window_data) > 1:
            window_data_sorted = window_data.sort_values('datetime')
            time_diffs = window_data_sorted['datetime'].diff().dt.total_seconds()
            if not time_diffs.empty and time_diffs.mean() > 0:
                mtbe = time_diffs.mean()

        return {
            '5min_counter': total_count,
            '5min_mtbe': mtbe,
            '5min_read': read_errors,
            '5min_scrub': scrub_errors,
            '5min_soft': soft_errors,
            '5min_hard': hard_errors
        }

    def _generate_component_features(self, month_data, current_time):
        """生成组件故障特征"""
        component_features = {
            '5min_socket_error': 0, '5min_channel_error': 0,
            '5min_bank_error': 0, '5min_row_error': 0,
            '5min_column_error': 0, '5min_cell_error': 0,
            '5min_random_error': 0
        }

        if month_data.empty:
            return component_features

        recent_start = current_time - datetime.timedelta(hours=1)
        
        if 'datetime' in month_data.columns:
            recent_data = month_data[month_data['datetime'] >= recent_start]
        else:
            recent_data = month_data

        if recent_data.empty:
            return component_features

        error_count = len(recent_data)

        if error_count > 1000:
            component_features['5min_socket_error'] = 1

        if 'bankid' in recent_data.columns:
            bank_counts = recent_data['bankid'].value_counts()
            if len(bank_counts) > 0 and bank_counts.iloc[0] > 100:
                component_features['5min_bank_error'] = 1

        if error_count < 10:
            component_features['5min_random_error'] = 1

        return component_features

    def _generate_statistical_features(self, month_data, latest_time, window_seconds):
        """生成统计特征"""
        window_start = latest_time - datetime.timedelta(seconds=window_seconds)
        
        if 'datetime' in month_data.columns:
            window_data = month_data[month_data['datetime'] >= window_start].copy()
        else:
            window_data = month_data.copy()

        features = {}

        if window_data.empty:
            for level in ['socket', 'channel', 'bank', 'row', 'col', 'cell']:
                features['5min_{}_count'.format(level)] = 0
                features['5min_{}_mean'.format(level)] = 0
                features['5min_{}_median'.format(level)] = 0
                features['5min_{}_std'.format(level)] = 0
            return features

        levels = {
            'socket': ['memoryid'],
            'channel': ['memoryid'],
            'bank': ['bankid'],
            'row': ['row'],
            'col': ['col'],
            'cell': ['row', 'col']
        }

        for level_name, group_cols in levels.items():
            if all(col in window_data.columns for col in group_cols):
                if len(group_cols) == 1:
                    col = group_cols[0]
                    counts = window_data[col].value_counts()
                else:
                    counts = window_data.groupby(group_cols).size()

                if len(counts) > 0:
                    features['5min_{}_count'.format(level_name)] = len(counts)
                    features['5min_{}_mean'.format(level_name)] = counts.mean()
                    features['5min_{}_median'.format(level_name)] = counts.median()
                    std_val = counts.std()
                    features['5min_{}_std'.format(level_name)] = std_val if not np.isnan(std_val) else 0
                else:
                    features['5min_{}_count'.format(level_name)] = 0
                    features['5min_{}_mean'.format(level_name)] = 0
                    features['5min_{}_median'.format(level_name)] = 0
                    features['5min_{}_std'.format(level_name)] = 0
            else:
                features.update({
                    '5min_{}_count'.format(level_name): 0,
                    '5min_{}_mean'.format(level_name): 0,
                    '5min_{}_median'.format(level_name): 0,
                    '5min_{}_std'.format(level_name): 0
                })

        return features

    def add_failure_label_parallel(self, features_df, use_multiclass=True):
        """并行添加故障标签"""
        if features_df.empty or self.failure_df.empty:
            features_df = features_df.copy()
            features_df['failure'] = 0
            features_df['failure_type'] = 0
            return features_df

        if 'timestamp' not in features_df.columns:
            features_df = features_df.copy()
            features_df['failure'] = 0
            features_df['failure_type'] = 0
            return features_df

        # 转换时间
        features_df = features_df.copy()
        features_df['timestamp_dt'] = pd.to_datetime(features_df['timestamp'], errors='coerce')
        
        # 按服务器分组并行处理
        servers = features_df['sid'].unique()
        
        # 准备参数列表
        args_list = []
        for sid in servers:
            server_df = features_df[features_df['sid'] == sid]
            args_list.append((
                sid,
                server_df,
                self.failure_df,      # 传递 failures_df
                self.label_hours,     # 传递 label_hours
                use_multiclass        # 传递 use_multiclass
            ))

        with Pool(processes=self.num_cores) as pool:
            results = pool.map(self._assign_labels_to_server, args_list)
        
        # 合并结果
        result_df = pd.concat(results, ignore_index=True)
        result_df.drop(columns=['timestamp_dt'], inplace=True, errors='ignore')
        
        return result_df

    @staticmethod
    def _assign_labels_to_server(args):
        """为单个服务器分配标签（静态方法，可序列化）"""
        sid, server_df, failures_df, label_hours, use_multiclass = args
        
        if server_df.empty:
            return server_df
        
        server_df = server_df.copy()
        server_df['failure'] = 0
        server_df['failure_type'] = 0
        
        # 获取该服务器的故障记录
        failures = failures_df[failures_df['sid'] == sid]
        
        for _, fail in failures.iterrows():
            fail_time = fail['failed_datetime']
            fail_type = fail['failure_type']
            
            # 计算时间差
            time_diff = (fail_time - server_df['timestamp_dt']).dt.total_seconds() / 3600.0
            
            # 在预测窗口内的记录
            mask = (time_diff >= 0) & (time_diff <= label_hours)
            
            if use_multiclass:
                # 使用向量化操作更新 failure_type
                for idx in server_df[mask].index:
                    server_df.at[idx, 'failure_type'] = max(
                        server_df.at[idx, 'failure_type'], fail_type
                    )
            else:
                server_df.loc[mask, 'failure'] = 1
        
        if use_multiclass:
            server_df['failure'] = (server_df['failure_type'] > 0).astype(int)
        
        return server_df

    def add_static_features(self, features_df):
        """添加服务器静态特征（优化版）"""
        if features_df.empty or self.inventory_df.empty:
            return features_df

        if 'sid' not in features_df.columns:
            return features_df

        features_df = features_df.copy()
        
        # 预先构建映射
        if 'DRAM_model' in self.inventory_df.columns:
            for model in self.inventory_df['DRAM_model'].unique():
                sids = set(self.inventory_df[self.inventory_df['DRAM_model'] == model]['sid'])
                features_df['dram_model_{}'.format(model)] = features_df['sid'].apply(
                    lambda x: 1 if x in sids else 0
                )

        if 'DIMM_number' in self.inventory_df.columns:
            for num in self.inventory_df['DIMM_number'].unique():
                sids = set(self.inventory_df[self.inventory_df['DIMM_number'] == num]['sid'])
                features_df['dimm_num_{}'.format(num)] = features_df['sid'].apply(
                    lambda x: 1 if x in sids else 0
                )

        if 'server_manufacturer' in self.inventory_df.columns:
            for mfg in self.inventory_df['server_manufacturer'].unique():
                sids = set(self.inventory_df[self.inventory_df['server_manufacturer'] == mfg]['sid'])
                features_df['manufacturer_{}'.format(mfg)] = features_df['sid'].apply(
                    lambda x: 1 if x in sids else 0
                )

        return features_df