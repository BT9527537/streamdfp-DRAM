# utils/basic.py
import sys
import os
import pandas as pd
import datetime
import numpy as np


class MemoryBasicOperation:
    """专门用于内存数据处理的基础操作类"""
    
    def __init__(self, data_path, cur_date, server_filter, columns, features,label_days=7):
        """
        初始化内存数据处理
        """
        self.data_path = data_path
        self.cur_date = cur_date
        self.server_filter = server_filter
        self.columns = columns
        self.features = features
        self.label_days = label_days  # 用于定义“未来多少天内算故障”

        # 加载静态数据
        inventory_path = os.path.join(data_path, "inventory.csv")
        if os.path.exists(inventory_path):
            self.inventory_df = pd.read_csv(inventory_path)
        else:
            self.inventory_df = pd.DataFrame()
            print("警告: 找不到 inventory.csv 文件")

        #  加载并标准化故障工单
        self.failure_df = self._load_failure_data()

        # 加载mcelog数据
        self.mcelog_df = self._load_mcelog_data()
    
    def _normalize_year_to_2018(self, time_str):
        """
        将任意时间字符串的年份替换为2018
        """
        try:
            # 使用正则提取日期时间部分（兼容多种分隔符）
            # 匹配：YYYY-M-D H:M:S 或 Y-M-D H:M:S 等
            match = re.match(r'(\d+)[^\d]+(\d+)[^\d]+(\d+)\s+(\d+):(\d+):(\d+)', str(time_str))
            if not match:
                return "2018-01-01 00:00:00"
            
            year, month, day, hour, minute, second = match.groups()
            # 强制年份为2018，其他字段转为两位数
            month = str(int(month)).zfill(2)
            day = str(int(day)).zfill(2)
            hour = str(int(hour)).zfill(2)
            minute = str(int(minute)).zfill(2)
            second = str(int(second)).zfill(2)
            
            return f"2018-{month}-{day} {hour}:{minute}:{second}"
        except:
            return "2018-01-01 00:00:00"
    
    def _load_failure_data(self):
        """加载故障工单，并标准化时间为2018年"""
        ticket_path = os.path.join(self.data_path, "trouble_tickets.csv")
        if not os.path.exists(ticket_path):
            print("警告: 找不到 trouble_tickets.csv 文件")
            return pd.DataFrame(columns=['sid', 'failure_type', 'failed_time'])

        try:
            df = pd.read_csv(ticket_path)
            if 'failed_time' in df.columns and 'sid' in df.columns:
                df['failed_time_norm'] = df['failed_time'].apply(self._normalize_year_to_2018)
                df['failed_datetime'] = pd.to_datetime(df['failed_time_norm'], format='%Y-%m-%d %H:%M:%S')
                # 只保留我们关心的故障类型（比如 type=2,3 表示内存相关）
                df = df[df['failure_type'].isin([2, 3])].copy()
            return df
        except Exception as e:
            print(f"加载故障工单失败: {e}")
            return pd.DataFrame(columns=['sid', 'failure_type', 'failed_time'])
    
    def add_failure_label(self, features_df):
        """
        为特征表 features_df 添加 'failure' 标签列
        规则：若某服务器 (sid) 在 timestamp 之后 label_days 天内发生故障，则 failure=1
        """
        if features_df.empty or self.failure_df.empty:
            features_df['failure'] = 0
            return features_df

        # 确保 features_df 有 'timestamp' 列（应为 datetime 类型）
        if 'timestamp' not in features_df.columns:
            features_df['failure'] = 0
            return features_df

        # 将 timestamp 转为 datetime（如果还不是）
        features_df['timestamp_dt'] = pd.to_datetime(features_df['timestamp'])

        # 初始化标签为 0
        features_df['failure'] = 0

        # 按 sid 分组处理，提高效率
        for sid, group in features_df.groupby('sid'):
            # 获取该服务器的所有故障时间（已标准化为2018年）
            failures = self.failure_df[self.failure_df['sid'] == sid]['failed_datetime']
            if failures.empty:
                continue

            failure_times = failures.values  # numpy array of timestamps

            # 对该服务器的每个样本
            for idx in group.index:
                t = features_df.at[idx, 'timestamp_dt']
                future_limit = t + pd.Timedelta(days=self.label_days)

                # 检查是否存在故障时间 ∈ [t, future_limit)
                if np.any((failure_times >= t) & (failure_times < future_limit)):
                    features_df.at[idx, 'failure'] = 1

        # 清理临时列
        features_df.drop(columns=['timestamp_dt'], inplace=True)
        return features_df

    def _load_mcelog_data(self):
        """加载mcelog数据，并将所有年份替换为2018以避免pandas时间越界"""
        mcelog_path = os.path.join(self.data_path, "mcelog.csv")
        if not os.path.exists(mcelog_path):
            print("警告: 找不到 mcelog.csv 文件")
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(mcelog_path)
            
            # 过滤错误类型（只保留类型1和2）
            if 'error_type' in df.columns:
                df = df[df['error_type'] < 3]
            
            # 将 error_time 的年份全部替换为 2018
            if 'error_time' in df.columns:
                df['error_time_normalized'] = df['error_time'].apply(self._normalize_year_to_2018)
                # 现在可以安全地转换为 datetime
                df['datetime'] = pd.to_datetime(df['error_time_normalized'], format='%Y-%m-%d %H:%M:%S')
            else:
                df['datetime'] = pd.Timestamp('2018-01-01')
            
            return df
            
        except Exception as e:
            print("读取mcelog数据错误: {}".format(e))
            return pd.DataFrame()
    
    def offset_all_time(self, time_str):
        """将时间字符串转换为偏移量（秒）- 安全版本"""
        try:
            # 处理格式为 "0001-06-14 06:40:59" 的时间
            month = int(time_str[5:7])
            day = int(time_str[8:10])
            hour = int(time_str[11:13])
            minute = int(time_str[14:16])
            second = int(time_str[17:19])
            
            # 简单计算偏移（假设从0001-01-02开始）
            # 每月按30天计算
            month_days = (month - 1) * 30
            day_offset = month_days + (day - 2)  # 从1月2日开始
            
            # 如果day_offset为负，说明是1月1日
            if day_offset < 0:
                day_offset = -1  # 1月1日设为-1天
            
            offset = day_offset * 24 * 3600 + hour * 3600 + minute * 60 + second
            return offset
        except:
            return 0
    
    def read_memory_data(self, window_minutes=5):
        """
        读取指定时间窗口的内存错误数据
        """
        if self.mcelog_df.empty:
            # 返回空数据框并更新时间
            next_time = self.cur_date + datetime.timedelta(minutes=window_minutes)
            return pd.DataFrame(), next_time
        
        try:
            # 计算当前时间偏移量
            current_offset = self.offset_all_time(self.cur_date.strftime('%Y-%m-%d %H:%M:%S'))
            
            # 计算窗口边界
            start_offset = current_offset
            end_offset = current_offset + window_minutes * 60
            
            # 过滤当前时间窗口的数据
            window_df = self.mcelog_df.copy()
            window_df['offset'] = window_df['error_time'].apply(self.offset_all_time)
            
            window_df = window_df[
                (window_df['offset'] >= start_offset) & 
                (window_df['offset'] < end_offset)
            ].copy()
            
            # 过滤服务器
            if self.server_filter:
                window_df = window_df[window_df['sid'].isin(self.server_filter)]
            
            # 更新时间
            next_time = self.cur_date + datetime.timedelta(minutes=window_minutes)
            
            return window_df, next_time
            
        except Exception as e:
            print("读取数据错误: {}".format(e))
            next_time = self.cur_date + datetime.timedelta(minutes=window_minutes)
            return pd.DataFrame(), next_time
    
    def generate_memory_features(self, df, window_seconds=300, current_time=None):
        """
        为内存错误数据生成特征
        """
        if df.empty:
            return self._get_empty_features_df()
        
        features_list = []
        
        # 处理每个服务器
        if 'sid' in df.columns:
            server_groups = df.groupby('sid')
            
            for sid, server_df in server_groups:
                server_features = self._generate_single_server_features(server_df, window_seconds, current_time)
                if server_features is not None:
                    features_list.append(server_features)
        
        if features_list:
            features_df = pd.concat(features_list, ignore_index=True)
        else:
            features_df = self._get_empty_features_df()
        
        return features_df
    
    def _get_empty_features_df(self):
        """创建空的特征数据框"""
        base_columns = ['timestamp', 'sid']
        
        # 计数器特征
        counter_features = ['counter', 'mtbe', 'read', 'scrub', 'soft', 'hard']
        
        # 组件故障特征
        component_features = ['socket_error', 'channel_error', 'bank_error', 
                             'row_error', 'column_error', 'cell_error', 'random_error']
        
        # 统计特征
        statistical_features = []
        for level in ['socket', 'channel', 'bank', 'row', 'col', 'cell']:
            for stat in ['count', 'mean', 'median', 'std']:
                statistical_features.append('{}_{}'.format(level, stat))
        
        # 组合所有特征列
        all_features = base_columns + ['5min_{}'.format(f) for f in counter_features] + \
                      ['5min_{}'.format(f) for f in component_features] + \
                      ['5min_{}'.format(f) for f in statistical_features]
        
        return pd.DataFrame(columns=all_features)
    
    def _generate_single_server_features(self, server_df, window_seconds, current_time=None):
        """为单个服务器生成特征"""
        if server_df.empty:
            return None
        
        # 获取时间窗口
        if 'datetime' in server_df.columns:
            latest_time = server_df['datetime'].max()
            
            # 获取最近30天的数据用于特征计算
            month_start = latest_time - datetime.timedelta(days=30)
            month_data = server_df[server_df['datetime'] >= month_start].copy()
            
            if month_data.empty:
                month_data = server_df.copy()
        else:
            # 如果没有datetime列，使用所有数据
            month_data = server_df.copy()
            latest_time = current_time
        
        # 1. 生成计数器特征
        counter_features = self._generate_counter_features(month_data, latest_time, window_seconds)
        
        # 2. 生成组件故障特征
        component_features = self._generate_component_features(month_data, latest_time)
        
        # 3. 生成统计特征
        statistical_features = self._generate_statistical_features(month_data, latest_time, window_seconds)
        
        # 合并所有特征
        if current_time is not None:
            ts = current_time
        else:
            ts = self.cur_date

        features = {
            'timestamp': ts.strftime('%Y-%m-%d %H:%M:%S'),
            'sid': server_df['sid'].iloc[0] if 'sid' in server_df.columns else 'unknown'
        }
        
        features.update(counter_features)
        features.update(component_features)
        features.update(statistical_features)
        
        return pd.DataFrame([features])
    
    def _generate_counter_features(self, month_data, latest_time, window_seconds):
        """生成计数器特征"""
        # 获取5分钟窗口内的数据
        window_start = latest_time - datetime.timedelta(seconds=window_seconds)
        
        if 'datetime' in month_data.columns:
            window_data = month_data[
                month_data['datetime'] >= window_start
            ].copy()
        else:
            window_data = month_data.copy()
        
        if window_data.empty:
            return {
                '5min_counter': 0,
                '5min_mtbe': 0,
                '5min_read': 0,
                '5min_scrub': 0,
                '5min_soft': 0,
                '5min_hard': 0
            }
        
        # 计算基本统计
        total_count = len(window_data)
        
        # 统计不同类型的错误
        read_errors = 0
        scrub_errors = 0
        if 'error_type' in window_data.columns:
            read_errors = len(window_data[window_data['error_type'] == 1])
            scrub_errors = len(window_data[window_data['error_type'] == 2])
        
        # 简化：软硬错误判断
        soft_errors = int(total_count * 0.7)  # 假设70%是软错误
        hard_errors = int(total_count * 0.3)  # 假设30%是硬错误
        
        # 计算MTBE（简化）
        mtbe = 0
        if 'datetime' in window_data.columns and len(window_data) > 1:
            window_data = window_data.sort_values('datetime')
            time_diffs = window_data['datetime'].diff().dt.total_seconds()
            mtbe = time_diffs.mean() if not time_diffs.empty and time_diffs.mean() > 0 else 0
        
        return {
            '5min_counter': total_count,
            '5min_mtbe': mtbe,
            '5min_read': read_errors,
            '5min_scrub': scrub_errors,
            '5min_soft': soft_errors,
            '5min_hard': hard_errors
        }
    
    def _generate_component_features(self, month_data, current_time):
        """生成组件故障特征（简化版本）"""
        component_features = {
            '5min_socket_error': 0,
            '5min_channel_error': 0,
            '5min_bank_error': 0,
            '5min_row_error': 0,
            '5min_column_error': 0,
            '5min_cell_error': 0,
            '5min_random_error': 0
        }
        
        if month_data.empty:
            return component_features
        
        # 获取最近1小时的数据
        recent_start = current_time - datetime.timedelta(hours=1)
        
        if 'datetime' in month_data.columns:
            recent_data = month_data[month_data['datetime'] >= recent_start]
        else:
            recent_data = month_data
        
        if recent_data.empty:
            return component_features
        
        # 简单的错误密度检测
        error_count = len(recent_data)
        
        # 如果错误数量很多，可能是高级别组件故障
        if error_count > 1000:
            component_features['5min_socket_error'] = 1
        
        # 检查错误是否集中在特定bank
        if 'bankid' in recent_data.columns:
            bank_counts = recent_data.groupby('bankid').size()
            if len(bank_counts) > 0 and bank_counts.max() > 100:
                component_features['5min_bank_error'] = 1
        
        # 检查是否为随机错误
        if error_count < 10:
            component_features['5min_random_error'] = 1
        
        return component_features
    
    def _generate_statistical_features(self, month_data, latest_time, window_seconds):
        """生成统计特征"""
        # 获取5分钟窗口内的数据
        window_start = latest_time - datetime.timedelta(seconds=window_seconds)
        
        if 'datetime' in month_data.columns:
            window_data = month_data[
                month_data['datetime'] >= window_start
            ].copy()
        else:
            window_data = month_data.copy()
        
        features = {}
        
        if window_data.empty:
            # 填充默认值
            for level in ['socket', 'channel', 'bank', 'row', 'col', 'cell']:
                features['5min_{}_count'.format(level)] = 0
                features['5min_{}_mean'.format(level)] = 0
                features['5min_{}_median'.format(level)] = 0
                features['5min_{}_std'.format(level)] = 0
            return features
        
        # 计算各层级的统计信息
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
                # 按层级分组并计算错误计数
                if len(group_cols) == 1:
                    col = group_cols[0]
                    if col in window_data.columns:
                        counts = window_data[col].value_counts()
                else:
                    # 多列分组
                    grouped = window_data.groupby(group_cols).size()
                    counts = grouped
                
                if len(counts) > 0:
                    features['5min_{}_count'.format(level_name)] = len(counts)
                    features['5min_{}_mean'.format(level_name)] = counts.mean()
                    features['5min_{}_median'.format(level_name)] = counts.median()
                    features['5min_{}_std'.format(level_name)] = counts.std()
                else:
                    features['5min_{}_count'.format(level_name)] = 0
                    features['5min_{}_mean'.format(level_name)] = 0
                    features['5min_{}_median'.format(level_name)] = 0
                    features['5min_{}_std'.format(level_name)] = 0
            else:
                # 缺少必要的列
                features.update({
                    '5min_{}_count'.format(level_name): 0,
                    '5min_{}_mean'.format(level_name): 0,
                    '5min_{}_median'.format(level_name): 0,
                    '5min_{}_std'.format(level_name): 0
                })
        
        return features
    
    def add_static_features(self, features_df):
        """添加服务器静态特征（one-hot编码）"""
        if features_df.empty or self.inventory_df.empty:
            return features_df
        
        # 确保sid列存在
        if 'sid' not in features_df.columns:
            return features_df
        
        # DRAM模型编码
        if 'DRAM_model' in self.inventory_df.columns:
            dram_models = self.inventory_df['DRAM_model'].unique()
            for model in dram_models:
                model_servers = self.inventory_df[self.inventory_df['DRAM_model'] == model]['sid'].unique()
                features_df['dram_model_{}'.format(model)] = features_df['sid'].apply(
                    lambda x: 1 if x in model_servers else 0
                )
        
        # DIMM数量编码
        if 'DIMM_number' in self.inventory_df.columns:
            dimm_numbers = self.inventory_df['DIMM_number'].unique()
            for num in dimm_numbers:
                num_servers = self.inventory_df[self.inventory_df['DIMM_number'] == num]['sid'].unique()
                features_df['dimm_num_{}'.format(num)] = features_df['sid'].apply(
                    lambda x: 1 if x in model_servers else 0
                )
        
        # 服务器制造商编码
        if 'server_manufacturer' in self.inventory_df.columns:
            manufacturers = self.inventory_df['server_manufacturer'].unique()
            for mfg in manufacturers:
                mfg_servers = self.inventory_df[self.inventory_df['server_manufacturer'] == mfg]['sid'].unique()
                features_df['manufacturer_{}'.format(mfg)] = features_df['sid'].apply(
                    lambda x: 1 if x in mfg_servers else 0
                )
        
        return features_df