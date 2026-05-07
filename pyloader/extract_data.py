#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据提取脚本
从原始数据中提取前10个sid的相关数据，并保存到data_min目录
"""

import pandas as pd
import os
import sys
from datetime import datetime, timedelta

def normalize_year_to_2018(time_series):
    """
    将时间字符串的年份标准化为2018年
    处理格式如: 0001-01-17 12:00:00 -> 2018-01-17 12:00:00
    """
    if time_series.empty:
        return time_series
    
    str_series = time_series.astype(str)
    # 提取月、日、时、分、秒
    extracted = str_series.str.extract(
        r'(\d+)[^\d]+(\d+)[^\d]+(\d+)\s+(\d+):(\d+):(\d+)',
        expand=True
    )
    
    if extracted.dropna().empty:
        return pd.Series(["2018-01-01 00:00:00"] * len(time_series), index=time_series.index)
    
    # 补齐两位数
    for col in [1, 2, 3, 4, 5]:
        extracted[col] = extracted[col].astype(int).astype(str).str.zfill(2)
    
    # 固定使用2018年
    result = "2018-" + extracted[1] + "-" + extracted[2] + " " + \
             extracted[3] + ":" + extracted[4] + ":" + extracted[5]
    result = result.fillna("2018-01-01 00:00:00")
    
    return result

def extract_top_sids_from_mcelog(data_path, start_time_str, sample_hours=3):
    """
    从mcelog_sorted.csv中提取前10个不同的sid
    """
    print("\n=== 步骤1: 提取前10个sid ===")
    mcelog_path = os.path.join(data_path, "mcelog_sorted.csv")
    
    if not os.path.exists(mcelog_path):
        print(f"错误: 找不到文件 {mcelog_path}")
        return None
    
    # 读取mcelog文件
    print(f"读取文件: {mcelog_path}")
    df = pd.read_csv(mcelog_path)
    print(f"原始数据行数: {len(df)}")
    
    # 标准化时间
    print("标准化时间格式...")
    df['error_time_norm'] = normalize_year_to_2018(df['error_time'])
    df['error_datetime'] = pd.to_datetime(df['error_time_norm'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    
    # 转换起始时间
    start_time = datetime.strptime(start_time_str, "%Y-%m-%d %H:%M:%S")
    end_time = start_time + timedelta(hours=sample_hours)
    
    print(f"时间范围: {start_time} 到 {end_time}")
    
    # 筛选时间范围内的数据
    mask = (df['error_datetime'] >= start_time) & (df['error_datetime'] <= end_time)
    time_filtered_df = df[mask].copy()
    
    print(f"时间范围内数据行数: {len(time_filtered_df)}")
    
    # 获取唯一的sid
    unique_sids = time_filtered_df['sid'].unique()
    print(f"时间范围内唯一的sid数量: {len(unique_sids)}")
    
    # 取前10个sid
    top_sids = unique_sids[:10] if len(unique_sids) >= 10 else unique_sids
    print(f"提取的前{len(top_sids)}个sid: {list(top_sids)}")
    
    return top_sids

def extract_mcelog_data(data_path, output_path, top_sids, start_time_str, sample_hours=3):
    """
    提取mcelog_sorted.csv中指定sid和时间范围的数据
    """
    print("\n=== 步骤2: 提取mcelog数据 ===")
    input_file = os.path.join(data_path, "mcelog_sorted.csv")
    output_file = os.path.join(output_path, "mcelog_min.csv")
    
    # 读取数据
    df = pd.read_csv(input_file)
    print(f"原始数据行数: {len(df)}")
    
    # 标准化时间
    df['error_time_norm'] = normalize_year_to_2018(df['error_time'])
    df['error_datetime'] = pd.to_datetime(df['error_time_norm'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    
    # 转换时间范围
    start_time = datetime.strptime(start_time_str, "%Y-%m-%d %H:%M:%S")
    end_time = start_time + timedelta(hours=sample_hours)
    
    # 筛选条件
    mask_sid = df['sid'].isin(top_sids)
    mask_time = (df['error_datetime'] >= start_time) & (df['error_datetime'] <= end_time)
    mask = mask_sid & mask_time
    
    filtered_df = df[mask].copy()
    
    # 删除临时列
    filtered_df = filtered_df.drop(['error_time_norm', 'error_datetime'], axis=1)
    
    print(f"筛选后数据行数: {len(filtered_df)}")
    print(f"涉及的sid: {filtered_df['sid'].unique()}")
    
    # 保存数据
    filtered_df.to_csv(output_file, index=False)
    print(f"保存到: {output_file}")
    
    return filtered_df

def extract_inventory_data(data_path, output_path, top_sids):
    """
    提取inventory.csv中指定sid的数据
    """
    print("\n=== 步骤3: 提取inventory数据 ===")
    input_file = os.path.join(data_path, "inventory.csv")
    output_file = os.path.join(output_path, "inventory_min.csv")
    
    if not os.path.exists(input_file):
        print(f"警告: 找不到文件 {input_file}")
        return None
    
    df = pd.read_csv(input_file)
    print(f"原始数据行数: {len(df)}")
    
    # 确保sid为字符串类型
    df['sid'] = df['sid'].astype(str)
    top_sids_str = [str(sid) for sid in top_sids]
    
    # 筛选
    mask = df['sid'].isin(top_sids_str)
    filtered_df = df[mask].copy()
    
    print(f"筛选后数据行数: {len(filtered_df)}")
    print(f"涉及的sid: {filtered_df['sid'].unique()}")
    
    # 保存
    filtered_df.to_csv(output_file, index=False)
    print(f"保存到: {output_file}")
    
    return filtered_df

def extract_trouble_tickets_data(data_path, output_path, top_sids):
    """
    提取trouble_tickets.csv中指定sid的数据
    注意：时间戳年份需要从0001转换为2018
    """
    print("\n=== 步骤4: 提取trouble_tickets数据 ===")
    input_file = os.path.join(data_path, "trouble_tickets.csv")
    output_file = os.path.join(output_path, "trouble_tickets_min.csv")
    
    if not os.path.exists(input_file):
        print(f"警告: 找不到文件 {input_file}")
        return None
    
    df = pd.read_csv(input_file)
    print(f"原始数据行数: {len(df)}")
    
    # 确保sid为字符串类型
    df['sid'] = df['sid'].astype(str)
    top_sids_str = [str(sid) for sid in top_sids]
    
    # 筛选sid
    mask = df['sid'].isin(top_sids_str)
    filtered_df = df[mask].copy()
    
    # 标准化故障时间（如果需要）
    if 'failed_time' in filtered_df.columns:
        filtered_df['failed_time_original'] = filtered_df['failed_time']  # 保留原始值
        filtered_df['failed_time'] = normalize_year_to_2018(filtered_df['failed_time'])
        print("已将failed_time年份从0001转换为2018")
    
    print(f"筛选后数据行数: {len(filtered_df)}")
    print(f"涉及的sid: {filtered_df['sid'].unique()}")
    
    # 显示故障类型分布
    if 'failure_type' in filtered_df.columns:
        print(f"故障类型分布:\n{filtered_df['failure_type'].value_counts()}")
    
    # 保存
    filtered_df.to_csv(output_file, index=False)
    print(f"保存到: {output_file}")
    
    return filtered_df

def verify_extracted_data(output_path, top_sids):
    """
    验证提取的数据
    """
    print("\n=== 步骤5: 验证提取的数据 ===")
    
    # 检查文件是否存在
    files = ['mcelog_min.csv', 'inventory_min.csv', 'trouble_tickets_min.csv']
    for file in files:
        file_path = os.path.join(output_path, file)
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            print(f"✓ {file}: {len(df)} 行")
            
            # 显示前几个sid
            if 'sid' in df.columns:
                unique_sids = df['sid'].unique()
                print(f"  包含 {len(unique_sids)} 个sid: {list(unique_sids)[:5]}...")
        else:
            print(f"✗ {file}: 不存在")
    
    print(f"\n期望的sid列表: {list(top_sids)}")

def main():
    """
    主函数
    """
    print("=" * 60)
    print("数据提取脚本")
    print("=" * 60)
    
    # 路径配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "data")
    output_path = os.path.join(script_dir, "data_min")
    
    # 参数配置
    start_time_str = "2018-01-17 12:00:00"
    sample_hours = 3  # 从start_time开始往后3小时
    
    print(f"\n配置信息:")
    print(f"数据目录: {data_path}")
    print(f"输出目录: {output_path}")
    print(f"起始时间: {start_time_str}")
    print(f"时间范围: {sample_hours}小时")
    
    # 检查数据目录
    if not os.path.exists(data_path):
        print(f"\n错误: 数据目录不存在: {data_path}")
        print("请确保脚本在pyloader目录中运行")
        sys.exit(1)
    
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    print(f"\n创建输出目录: {output_path}")
    
    try:
        # 步骤1: 提取前10个sid
        top_sids = extract_top_sids_from_mcelog(data_path, start_time_str, sample_hours)
        
        if top_sids is None or len(top_sids) == 0:
            print("错误: 未找到任何sid")
            sys.exit(1)
        
        # 步骤2: 提取mcelog数据
        extract_mcelog_data(data_path, output_path, top_sids, start_time_str, sample_hours)
        
        # 步骤3: 提取inventory数据
        extract_inventory_data(data_path, output_path, top_sids)
        
        # 步骤4: 提取trouble_tickets数据
        extract_trouble_tickets_data(data_path, output_path, top_sids)
        
        # 步骤5: 验证
        verify_extracted_data(output_path, top_sids)
        
        print("\n" + "=" * 60)
        print("数据提取完成！")
        print(f"输出目录: {output_path}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()