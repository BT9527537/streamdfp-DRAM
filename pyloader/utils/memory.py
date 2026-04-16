import sys
import os
import datetime
import pandas as pd
import numpy as np

from utils.basic import MemoryBasicOperation


class MemoryStreamProcessor:

    FORGET_NO = "no"
    FORGET_SLI = "sliding"

    def __init__(
            self,
            data_path,
            cur_date,
            window_size,
            server_filter,
            columns,
            features,
            label,
            forget_type,
            dropna,
            delay,
            negative_window_size,
            label_hours,
            bl_transfer,
            date_format,
            num_cores=None):# 添加 num_cores 参数

        self.data_path = data_path
        self.cur_date = cur_date
        self.window_size = window_size
        self.server_filter = server_filter
        self.features = features
        self.label = label
        self.forget_type = forget_type
        self.dropna_option = dropna
        self.delay = delay
        self.negative_window_size = negative_window_size
        self.label_hours = label_hours
        self.bl_transfer = bl_transfer
        self.date_format = date_format
        self.num_cores = num_cores # 保存核心数设置
        self._validate_time_window_safety()

        total_minutes = self.window_size * 5
        self.start_date = self.cur_date - datetime.timedelta(minutes=total_minutes)

        self.basic_oper = MemoryBasicOperation(
            data_path,
            cur_date,
            server_filter,
            columns,
            features,
            label_hours=self.label_hours,
            num_cores=self.num_cores # 传递给 basic_oper
        )

        self.raw_buffer = pd.DataFrame()
        self.features_buffer = pd.DataFrame()
        self.new_data_start_index = 0

        self._initialize()

    def _validate_time_window_safety(self):
        min_safe_date = datetime.datetime(1, 1, 2)
        if self.cur_date < min_safe_date:
            raise ValueError("当前日期太小")

        max_window_minutes = max(
            self.window_size * 5,
            self.negative_window_size * 5
        )

        if max_window_minutes > 1440:
            raise ValueError("时间窗口过大")

        print("✓ 时间窗口验证通过")

    def _initialize(self):
        if not self.bl_transfer:
            for i in range(self.window_size):
                self.basic_oper.cur_date = self.cur_date
                raw_data, next_time = self.basic_oper.read_memory_data_parallel(
                    window_minutes=5
                )
                self.raw_buffer = pd.concat(
                    [self.raw_buffer, raw_data],
                    ignore_index=True
                )
                self.cur_date = next_time

            # 使用并行特征生成
            self.features_buffer = self.basic_oper.generate_memory_features_parallel(
                self.raw_buffer,
                window_seconds=300,
                current_time=self.cur_date
            )

            self.features_buffer = self.basic_oper.add_static_features(
                self.features_buffer
            )

            self.new_data_start_index = 0

        else:
            raw_data, next_time = self.basic_oper.read_memory_data_parallel(
                window_minutes=5
            )
            self.raw_buffer = raw_data
            self.cur_date = next_time

            self.features_buffer = self.basic_oper.generate_memory_features_parallel(
                self.raw_buffer,
                window_seconds=300
            )

            self.features_buffer = self.basic_oper.add_static_features(
                self.features_buffer
            )

    def buffering(self):
        if not self.bl_transfer:
            self._initialize()

    def get_current_features(self):
        return self.features_buffer.copy()

    def get_new_features_indices(self):
        return self.new_data_start_index

    def update_data(self):
        self.basic_oper.cur_date = self.cur_date

        new_raw_data, next_time = self.basic_oper.read_memory_data_parallel(
            window_minutes=5
        )

        self.cur_date = next_time

        if self.forget_type == self.FORGET_NO:
            self.new_data_start_index = len(self.raw_buffer)
            if not new_raw_data.empty:
                self.raw_buffer = pd.concat(
                    [self.raw_buffer, new_raw_data],
                    ignore_index=True
                )

        elif self.forget_type == self.FORGET_SLI:
            max_records = self.window_size * 100
            if len(self.raw_buffer) > max_records:
                self.raw_buffer = self.raw_buffer.tail(max_records // 2)
            self.new_data_start_index = len(self.raw_buffer)
            if not new_raw_data.empty:
                self.raw_buffer = pd.concat(
                    [self.raw_buffer, new_raw_data],
                    ignore_index=True
                )

        if not self.raw_buffer.empty:
            # 使用并行特征生成
            self.features_buffer = self.basic_oper.generate_memory_features_parallel(
                self.raw_buffer,
                window_seconds=300,
                current_time=self.cur_date
            )

            self.features_buffer = self.basic_oper.add_static_features(
                self.features_buffer
            )
        else:
            self.features_buffer = self.basic_oper._get_empty_features_df()

    def get_labeled_features(self, use_multiclass=True):
        df = self.get_current_features()
        if df.empty:
            return df
        # 使用并行标签分配
        return self.basic_oper.add_failure_label_parallel(df, use_multiclass=use_multiclass)