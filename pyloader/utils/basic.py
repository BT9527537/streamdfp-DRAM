"""
utils/basic.py
专门用于内存数据处理的基础操作类
预加载全量数据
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

    def __init__(self, data_path, cur_date, server_filter, columns, features, label_hours=7*24, num_cores=None):
        """
        初始化内存数据处理
        :param data_path: 数据目录路径
        :param cur_date: 当前处理时间
        :param server_filter: 服务器过滤列表
        :param columns: 需要的列
        :param features: 特征列表
        :param label_hours: 用于定义"未来多少小时内算故障"
        :param num_cores: 并行处理使用的CPU核心数
        """
        self.data_path = data_path
        self.cur_date = cur_date
        self.server_filter = server_filter
        self.columns = columns
        self.features = features
        self.label_hours = label_hours

        # 加载静态数据（这些是小文件，没问题）
        inventory_path = os.path.join(data_path, "inventory.csv")
        if os.path.exists(inventory_path):
            self.inventory_df = pd.read_csv(inventory_path)
            # 确保 sid 为字符串类型
            self.inventory_df['sid'] = self.inventory_df['sid'].astype(str)
        else:
            self.inventory_df = pd.DataFrame()

        # 加载故障工单（小文件）
        self.failure_df = self._load_failure_data()
        
        # mcelog文件路径
        self.mcelog_path = os.path.join(data_path, "mcelog_sorted.csv")

        if not os.path.exists(self.mcelog_path):
            raise FileNotFoundError(f"找不到 mcelog 文件: {self.mcelog_path}")

        print("正在全量加载 mcelog 数据...（可能较慢）")

        self.mcelog_df = pd.read_csv(self.mcelog_path)

        # 基础校验
        required_cols = ['error_time', 'sid']
        missing_cols = [c for c in required_cols if c not in self.mcelog_df.columns]
        if missing_cols:
            raise ValueError(f"mcelog 文件缺少必要字段: {missing_cols}")

        # 预解析时间（一次性做掉，后面避免重复解析）
        self.mcelog_df['datetime'] = self.mcelog_df['error_time'].apply(
            self._parse_time_to_datetime
        )

        # 删除解析失败的数据
        self.mcelog_df = self.mcelog_df.dropna(subset=['datetime'])

        print(f"mcelog 数据加载完成，共 {len(self.mcelog_df)} 条记录")
        
        # 设置并行处理的CPU核心数
        if num_cores is None:
            import multiprocessing
            total_cores = multiprocessing.cpu_count()
            # 保留8个核心，至少使用1个
            self.num_cores = max(1, total_cores - 8)
        else:
            self.num_cores = num_cores
    
        print(f"BasicOperation 使用 {self.num_cores} 个CPU核心进行并行处理")
    
        # 记录上次读取到的文件位置（用于流式读取优化）
        self.last_file_position = 0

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
                # 确保 failure_type 是整数类型
                if 'failure_type' in df.columns:
                    df['failure_type'] = df['failure_type'].astype(int)
                df = df.dropna(subset=['failed_datetime'])
                print(f"加载故障工单完成，共 {len(df)} 条记录")
                return df
        except Exception as e:
            print(f"加载故障工单失败：{e}")
        
        return pd.DataFrame(columns=['sid', 'failure_type', 'failed_time'])

    def _parse_time_to_datetime(self, time_str):
        """将时间字符串解析为 datetime 对象"""
        try:
            match = re.match(r'(\d+)-(\d+)-(\d+)\s+(\d+):(\d+):(\d+)', str(time_str))
            if match:
                year, month, day, hour, minute, second = match.groups()
                return datetime.datetime(2018, int(month), int(day), 
                                        int(hour), int(minute), int(second))
        except Exception:
            pass
        return None

    def read_memory_data_streaming(self, window_minutes=5):
        """基于全量数据的窗口过滤（非流式）"""
        try:
            window_start = self.cur_date
            window_end = self.cur_date + datetime.timedelta(minutes=window_minutes)

            df = self.mcelog_df

            # 时间过滤（核心优化点）
            mask = (df['datetime'] >= window_start) & (df['datetime'] < window_end)
            window_data = df.loc[mask]

            if window_data.empty:
                next_time = window_end
                return pd.DataFrame(), next_time

            # error_type过滤
            if 'error_type' in window_data.columns:
                window_data = window_data[window_data['error_type'] < 3]

            # server过滤
            if self.server_filter:
                window_data = window_data[window_data['sid'].isin(self.server_filter)]

            result_df = window_data[['sid', 'datetime', 'error_type']].copy()

            next_time = window_end
            return result_df, next_time

        except Exception as e:
            print(f"读取数据错误：{e}")
            next_time = self.cur_date + datetime.timedelta(minutes=window_minutes)
            return pd.DataFrame(), next_time

    def generate_memory_features_parallel(self, df, window_seconds=300, current_time=None):
        """并行生成内存错误特征"""
        if df.empty:
            return self._get_empty_features_df()

        servers = df['sid'].unique()
        
        if len(servers) == 0:
            return self._get_empty_features_df()
        
        print(f"并行处理 {len(servers)} 个服务器的特征生成...")
        
        with Pool(processes=self.num_cores) as pool:
            func = partial(
                self._generate_single_server_features_parallel,
                window_seconds=window_seconds,
                current_time=current_time,
                all_data=df
            )
            results = pool.map(func, servers)
        
        features_list = [r for r in results if r is not None]
        
        if features_list:
            features_df = pd.concat(features_list, ignore_index=True)
            print(f"特征生成完成，共 {len(features_df)} 条记录")
        else:
            features_df = self._get_empty_features_df()
        
        return features_df

    def _generate_single_server_features_parallel(self, sid, window_seconds, current_time, all_data):
        """为单个服务器生成特征（在独立进程中运行）"""
        server_df = all_data[all_data['sid'] == sid].copy()
        
        if server_df.empty:
            return None

        if 'datetime' in server_df.columns:
            latest_time = server_df['datetime'].max()
            month_start = latest_time - datetime.timedelta(days=30)
            month_data = server_df[server_df['datetime'] >= month_start].copy()
            if month_data.empty:
                month_data = server_df.copy()
        else:
            month_data = server_df.copy()
            latest_time = current_time if current_time else self.cur_date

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
        """
        生成计数器特征（修正版）
        改为基于 TBE (Time Between Errors) 的真实计算，移除 70%/30% 的硬编码
        """
        window_start = latest_time - datetime.timedelta(seconds=window_seconds)
    
        # 1. 筛选当前窗口数据
        if 'datetime' in month_data.columns and not month_data.empty:
            window_data = month_data[month_data['datetime'] >= window_start].copy()
        else:
            window_data = pd.DataFrame()

        # 初始化特征
        base_features = {
            '5min_counter': 0,
            '5min_mtbe': 0,
            '5min_read': 0,
            '5min_scrub': 0,
            '5min_soft': 0,
            '5min_hard': 0
        }

        if window_data.empty:
            return base_features

        total_count = len(window_data)
    
        # 2. 统计 Read 和 Scrub (基于 error_type)
        # 假设 error_type: 1=Read, 2=Scrub, 其他=Unclassified
        read_errors = int((window_data['error_type'] == 1).sum())
        scrub_errors = int((window_data['error_type'] == 2).sum())
    
        # 3. 计算 MTBE (Mean Time Between Errors)
        mtbe = 0
        if total_count > 1 and 'datetime' in window_data.columns:
            window_data_sorted = window_data.sort_values('datetime')
            # 计算相邻错误的时间差（秒）
            time_diffs = window_data_sorted['datetime'].diff().dt.total_seconds()
            # 去掉第一个 NaN，计算平均值
            valid_diffs = time_diffs.dropna()
            if len(valid_diffs) > 0:
                mtbe = valid_diffs.mean()

        # 4. 计算 Hard/Soft (基于 TBE 逻辑，修正了原代码的硬编码)
        # 注意：这里我们复用当前窗口内的数据进行 TBE 计算
        # 逻辑：如果同一个物理地址（Cell）在短时间内重复报错，视为 Soft；如果间隔很长（或只报一次），视为 Hard
        # 这里简化逻辑：基于当前窗口内的数据计算 TBE，或者结合传入的 month_data 上下文
    
        soft_count = 0
        hard_count = 0
    
        # 定义物理地址的关键列（Cell 级别）
        cell_keys = ['memoryid', 'rankid', 'bankid', 'row', 'col']
        # 检查关键列是否存在
        existing_keys = [k for k in cell_keys if k in window_data.columns]
    
        if len(existing_keys) == len(cell_keys) and total_count > 0:
            # 按 Cell 分组
            grouped = window_data.groupby(existing_keys)
        
            # 遍历每个 Cell
            for cell_id, cell_group in grouped:
                cell_count = len(cell_group)
                if cell_count == 1:
                    # 单次报错视为 Hard Error
                    hard_count += 1
                else:
                    # 多次报错：计算时间间隔
                    # 将 datetime 转换为秒级时间戳进行计算
                    cell_group_sorted = cell_group.sort_values('datetime')
                    first_time = cell_group_sorted['datetime'].iloc[0]
                    last_time = cell_group_sorted['datetime'].iloc[-1]
                
                    # 计算该 Cell 的生存时间 (TBE)，单位：天
                    tbe_days = (last_time - first_time).total_seconds() / (3600 * 24)
                
                    # 离线代码逻辑：if np.round(x) >= 1 else 0
                    # 这里 x 是 TBE 天数
                    if np.round(tbe_days) >= 1:
                        # 视为 Hard Error (长期存在的错误)
                        hard_count += 1 
                    else:
                        # 视为 Soft Error (短时间内爆发的错误)
                        soft_count += 1
        else:
            # 如果没有物理地址信息，回退到简单的统计（或者根据业务规则）
            # 为了避免数据泄露，这里可以按比例分配，或者全部标记为 Soft
            # 为了贴近原意，这里我们假设如果没有 Cell 信息，全部算作 Soft (或者根据 error_type)
            soft_count = total_count

        # 5. 构建返回结果
        # 确保计数总和等于总数（处理浮点或逻辑误差）
        # 注意：Read 和 Scrub 是 error_type 的分类，Soft/Hard 是物理属性的分类，它们是正交的
        # 这里我们返回独立的计数器
        return {
            '5min_counter': total_count,
            '5min_mtbe': mtbe,
            '5min_read': read_errors,
            '5min_scrub': scrub_errors,
            '5min_soft': soft_count,
            '5min_hard': hard_count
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
        """并行添加故障标签（仅保留 failure_type，不生成 failure 列）"""
        if features_df.empty or self.failure_df.empty:
            features_df = features_df.copy()
            features_df['failure_type'] = 0  # 默认正常
            return features_df

        if 'timestamp' not in features_df.columns:
            features_df = features_df.copy()
            features_df['failure_type'] = 0
            if 'failure' in features_df.columns:
                features_df = features_df.drop(columns=['failure'])
            return features_df

        print(f"并行添加故障标签，处理 {len(features_df)} 条特征记录...")
        
        features_df = features_df.copy()
        features_df['timestamp_dt'] = pd.to_datetime(features_df['timestamp'], errors='coerce')
        
        servers = features_df['sid'].unique()
        
        with Pool(processes=self.num_cores) as pool:
            args_list = [
                (sid,
                features_df[features_df['sid'] == sid],
                self.failure_df,
                self.label_hours,
                use_multiclass)
                for sid in servers
            ]
            results = pool.map(self._assign_labels_to_server, args_list)
        
        result_df = pd.concat(results, ignore_index=True)
        result_df.drop(columns=['timestamp_dt'], inplace=True, errors='ignore')
        
        # 强制删除 failure 列（如果存在）
        if 'failure' in result_df.columns:
            result_df = result_df.drop(columns=['failure'])
            print("  [INFO] 删除 failure 列")
        
        # 确保 failure_type 是整数类型
        if 'failure_type' in result_df.columns:
            result_df['failure_type'] = result_df['failure_type'].astype(int)
        if use_multiclass:
            print(f"标签分布: {result_df['failure_type'].value_counts().sort_index().to_dict()}")
        
        return result_df

    @staticmethod
    def _assign_labels_to_server(args):
        """为单个服务器分配标签（静态方法，可序列化）"""
        sid, server_df, failures_df, label_hours, use_multiclass = args
        
        if server_df.empty:
            return server_df
        
        server_df = server_df.copy()
        server_df['failure_type'] = 0  # 默认正常
        
        failures = failures_df[failures_df['sid'] == sid]
        
        if failures.empty:
            return server_df
        
        for _, fail in failures.iterrows():
            fail_time = fail['failed_datetime']
            fail_type = fail['failure_type']
            
            time_diff = (fail_time - server_df['timestamp_dt']).dt.total_seconds() / 3600.0
            mask = (time_diff >= 0) & (time_diff <= label_hours)
            
            if use_multiclass:
                server_df.loc[mask, 'failure_type'] = server_df.loc[mask, 'failure_type'].combine(
                    pd.Series(fail_type), max, fill_value=0
                )
        
        return server_df

    def add_static_features(self, features_df):
        """添加服务器静态特征"""
        if features_df.empty or self.inventory_df.empty:
            return features_df

        if 'sid' not in features_df.columns:
            return features_df

        print("添加静态特征...")
        features_df = features_df.copy()
        features_df['sid'] = features_df['sid'].astype(str)
        
        if 'DRAM_model' in self.inventory_df.columns:
            dram_groups = self.inventory_df.groupby('DRAM_model')['sid'].apply(set)
            for model, sids in dram_groups.items():
                features_df[f'dram_model_{model}'] = features_df['sid'].isin(sids).astype(int)

        if 'DIMM_number' in self.inventory_df.columns:
            dimm_groups = self.inventory_df.groupby('DIMM_number')['sid'].apply(set)
            for num, sids in dimm_groups.items():
                features_df[f'dimm_num_{num}'] = features_df['sid'].isin(sids).astype(int)

        if 'server_manufacturer' in self.inventory_df.columns:
            mfg_groups = self.inventory_df.groupby('server_manufacturer')['sid'].apply(set)
            for mfg, sids in mfg_groups.items():
                features_df[f'manufacturer_{mfg}'] = features_df['sid'].isin(sids).astype(int)

        return features_df