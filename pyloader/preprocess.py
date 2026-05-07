#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
内存故障预测数据预处理运行脚本
"""
import sys
import os
import datetime

# 添加当前目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from run import process_memory_data


def main():
    print("=" * 60)
    print("Memory Failure Prediction - Stream Preprocess")
    print("=" * 60)

    # ===============================
    # 数据目录检查
    # ===============================
    data_dir = "./data/"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)

    required_files = [
        "inventory.csv",
        "mcelog_sorted.csv",
        "trouble_tickets.csv"
    ]
    
    missing = []
    for f in required_files:
        if not os.path.exists(os.path.join(data_dir, f)):
            missing.append(f)

    if len(missing) > 0:
        print("缺少数据文件:")
        for m in missing:
            print(" -", m)
        print("\n请将以下文件放入 ./data/ 目录:")
        print("inventory.csv")
        print("mcelog_sorted.csv")
        print("trouble_tickets.csv")
        return

    # ===============================
    # 输出目录
    # ===============================
    train_dir = "./train_arff/"
    os.makedirs(train_dir, exist_ok=True)

    # ===============================
    # 预处理参数
    # ===============================
    start_time = datetime.datetime.strptime(
        "2018-01-12 22:00:00", "%Y-%m-%d %H:%M:%S"
    )
    
    # ===============================
    # 选择标签模式
    # ===============================
    # use_multiclass = True:  生成4种故障类型 (0,1,2,3)
    # use_multiclass = False: 生成2种故障类型 (0,1)
    USE_MULTICLASS = True  # 设置为 False 可切换回二分类模式
    
    if USE_MULTICLASS:
        print("\n标签模式: 多分类 (4种标签: 0=正常, 1=软件故障, 2=硬件故障, 3=严重故障)")
    else:
        print("\n标签模式: 二分类 (2种标签: 0=正常, 1=故障)")

    process_memory_data(
        # 数据路径
        data_path=data_dir,
        # 时间格式
        date_format="%Y-%m-%d %H:%M:%S",
        # 起始时间
        start_date=start_time,
        # ===============================
        # 窗口参数
        # ===============================
        # 5min × 12 = 1小时特征窗口
        window_size=12,
        # 不限制服务器
        server_filter=[],
        # 原始日志字段
        columns=[
            'sid', 'memoryid', 'rankid', 'bankid',
            'row', 'col', 'error_type', 'error_time'
        ],
        # 自动生成特征
        features=[],
        # 标签列
        label=['failure'],
        # 滑动窗口
        forget_type="sliding",
        # 删除空值
        dropna=True,
        # ===============================
        # 负样本窗口
        # ===============================
        # 12小时负样本
        negative_window_size=144,
        # ===============================
        # 预测时间窗口
        # ===============================
        # 预测未来n小时故障
        label_hours=1,
        # 是否迁移学习
        bl_transfer=False,
        # ===============================
        # 输出格式
        # ===============================
        output_format="arff",
        # 输出目录
        train_path=train_dir,
        test_path=None,
        # ===============================
        # 生成窗口数量
        # ===============================
        # 12窗口 = 1小时数据
        iter_windows=864,  # 生成72小时数据
         # ===============================
        # 多分类开关
        # ===============================
        use_multiclass=USE_MULTICLASS
    )

    print("\n" + "=" * 60)
    print("数据处理完成")
    print("输出目录:", train_dir)
    print("=" * 60)

    if USE_MULTICLASS:
        print("标签列: failure_type (0=正常, 1=软件故障, 2=硬件故障, 3=杂项故障)")
    else:
        print("标签列: failure (0=正常, 1=故障)")
    
    print("=" * 60)

if __name__ == "__main__":
    main()