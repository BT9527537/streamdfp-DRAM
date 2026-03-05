import sys
import os
import datetime
import pandas as pd
import numpy as np
from utils.basic import MemoryBasicOperation

class MemoryStreamProcessor:
    """内存数据流处理器"""
    
    FORGET_NO = "no"        # 记住所有数据
    FORGET_SLI = "sliding"  # 滑动窗口
    
    def __init__(self, data_path, cur_date, window_size, server_filter, 
                 columns, features, label, forget_type, dropna, delay,
                 negative_window_size, label_days, bl_transfer, date_format):
        """
        初始化内存流处理器
        """
        self.data_path = data_path
        self.cur_date = cur_date
        self.window_size = window_size  # 5分钟窗口的数量
        self.server_filter = server_filter
        self.features = features
        self.label = label
        self.forget_type = forget_type
        self.dropna_option = dropna
        self.delay = delay
        self.negative_window_size = negative_window_size
        self.label_days = label_days
        self.bl_transfer = bl_transfer
        self.date_format = date_format
        
        # 验证时间窗口安全
        self._validate_time_window_safety()
        
        # 计算窗口开始时间（直接计算，因为窗口≤1天）
        total_minutes = self.window_size * 5
        self.start_date = self.cur_date - datetime.timedelta(minutes=total_minutes)
        
        # 初始化基础操作
        self.basic_oper = MemoryBasicOperation(
            data_path, cur_date, server_filter, columns, features
        )
        
        # 数据缓冲区
        self.raw_buffer = pd.DataFrame()
        self.features_buffer = pd.DataFrame()
        
        self.new_data_start_index = 0
        
        # 初始化
        self._initialize()
    
    def _validate_time_window_safety(self):
        """验证时间窗口是否安全"""
        # 确保当前日期 ≥ 0001-01-02
        min_safe_date = datetime.datetime(1, 1, 2)
        if self.cur_date < min_safe_date:
            raise ValueError(f"当前日期 {self.cur_date} 必须 ≥ {min_safe_date}")
        
        # 计算最大时间窗口（分钟）
        max_window_minutes = max(
            self.window_size * 5,  # 正样本窗口
            self.negative_window_size * 5  # 负样本窗口
        )
        
        # 确保不超过1天（1440分钟）
        if max_window_minutes > 1440:
            raise ValueError(f"时间窗口过大: {max_window_minutes} 分钟 > 1440 分钟（1天）")
        
        print(f"✓ 时间窗口验证通过: 最大窗口 {max_window_minutes} 分钟")

    def _initialize(self):
        """初始化数据缓冲区"""
        if not self.bl_transfer:
            # 标准模式：缓冲初始窗口数据
            for i in range(self.window_size):
                # 同步当前时间
                self.basic_oper.cur_date = self.cur_date
                raw_data, next_time = self.basic_oper.read_memory_data(window_minutes=5)
                self.raw_buffer = pd.concat([self.raw_buffer, raw_data], ignore_index=True)
                self.cur_date = next_time
            
            # 生成特征
            self.features_buffer = self.basic_oper.generate_memory_features(
                self.raw_buffer, window_seconds=300,current_time=self.cur_date
            )
            
            # 添加静态特征
            self.features_buffer = self.basic_oper.add_static_features(self.features_buffer)
            
            self.new_data_start_index = 0
        else:
            # 迁移学习模式
            raw_data, next_time = self.basic_oper.read_memory_data(window_minutes=5)
            self.raw_buffer = raw_data
            self.cur_date = next_time
            
            # 生成特征
            self.features_buffer = self.basic_oper.generate_memory_features(
                self.raw_buffer, window_seconds=300
            )
            
            # 添加静态特征
            self.features_buffer = self.basic_oper.add_static_features(self.features_buffer)
    
    def buffering(self):
        """缓冲数据（用于非迁移学习模式的完整初始化）"""
        if not self.bl_transfer:
            self._initialize()
    
    def get_current_features(self):
        """获取当前特征数据"""
        return self.features_buffer.copy()
    
    def get_new_features_indices(self):
        """获取新特征数据的起始索引"""
        return self.new_data_start_index
    
    def update_data(self):
        """
        更新数据：读取新的5分钟窗口数据并更新缓冲区
        """
        # 同步时间
        self.basic_oper.cur_date = self.cur_date  # ← 添加这一行
        
        # 读取新的5分钟窗口数据
        new_raw_data, next_time = self.basic_oper.read_memory_data(window_minutes=5)
        
        # 更新当前时间
        self.cur_date = next_time
        
        # 根据遗忘策略更新缓冲区
        if self.forget_type == self.FORGET_NO:
            # 记住所有数据
            self.new_data_start_index = len(self.raw_buffer)
            if not new_raw_data.empty:
                self.raw_buffer = pd.concat([self.raw_buffer, new_raw_data], ignore_index=True)
            
        elif self.forget_type == self.FORGET_SLI:
            # 滑动窗口：简单实现，只保留最近N个窗口的数据
            
            # 如果缓冲区太大，删除最旧的数据
            max_records = self.window_size * 100  # 估计值，每个窗口最多100条记录
            if len(self.raw_buffer) > max_records:
                # 保留最近的数据
                self.raw_buffer = self.raw_buffer.tail(max_records // 2)
            
            # 添加新数据
            self.new_data_start_index = len(self.raw_buffer)
            if not new_raw_data.empty:
                self.raw_buffer = pd.concat([self.raw_buffer, new_raw_data], ignore_index=True)
        
        # 重新生成特征
        if not self.raw_buffer.empty:
            self.features_buffer = self.basic_oper.generate_memory_features(
                self.raw_buffer, window_seconds=300,current_time=self.cur_date
            )
            
            # 添加静态特征
            self.features_buffer = self.basic_oper.add_static_features(self.features_buffer)
        else:
            self.features_buffer = self.basic_oper._get_empty_features_df()
    
    def clean_buffer(self):
        """清理缓冲区：删除旧的负样本"""
        if self.negative_window_size > 0 and not self.raw_buffer.empty:
            # 简单实现：如果缓冲区太大，删除一部分
            max_records = self.negative_window_size * 50  # 估计值
            if len(self.raw_buffer) > max_records:
                # 保留最近的数据
                self.raw_buffer = self.raw_buffer.tail(max_records)
    
    def get_labeled_features(self):
        """获取带 failure 标签的特征数据"""
        df = self.get_current_features()
        if df.empty:
            return df
        return self.basic_oper.add_failure_label(df)