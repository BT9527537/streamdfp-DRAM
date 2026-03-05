#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
内存数据预处理运行脚本
"""

import sys
import os
import datetime

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from run import process_memory_data

def main():
    """主函数"""
    print("=" * 60)
    print("内存故障预测数据预处理系统")
    print("=" * 60)
    
    # 检查数据目录
    data_dir = "./data/"
    if not os.path.exists(data_dir):
        print("创建数据目录...")
        os.makedirs(data_dir, exist_ok=True)
        print("请将 inventory.csv 和 mcelog.csv 放入 {} 目录".format(data_dir))
        return
    
    # 运行参数
    process_memory_data(
        data_path="./data/",
        date_format="%Y-%m-%d %H:%M:%S",
        start_date=datetime.datetime.strptime("2018-01-17 09:55:00", "%Y-%m-%d %H:%M:%S"),
        window_size=12,  # 1小时窗口
        server_filter=[],  # 处理所有服务器
        columns=['sid', 'memoryid', 'rankid', 'bankid', 'row', 'col', 'error_type', 'error_time'],
        features=[],
        label=['failure'],
        forget_type="sliding",
        dropna=True,
        negative_window_size=144,  # 12小时
        label_days=None,
        bl_transfer=False,
        output_format="arff",
        train_path="./train_arff/",
        test_path="./test/",
        iter_windows=24  
    )
    
    print("=" * 60)
    print("数据处理完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()