#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据诊断脚本 - 检查数据加载问题
"""

import pandas as pd
import datetime
import os

def diagnose_data():
    print("=" * 60)
    print("数据诊断脚本")
    print("=" * 60)
    
    # 1. 检查文件是否存在
    print("\n1. 检查数据文件:")
    data_path = "./data_min/"
    files = ['mcelog_min.csv', 'inventory_min.csv', 'trouble_tickets_min.csv']
    
    for file in files:
        file_path = os.path.join(data_path, file)
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"  ✓ {file}: {size:,} bytes")
        else:
            print(f"  ✗ {file}: 不存在")
            return
    
    # 2. 检查 mcelog_min.csv 的前几行
    print("\n2. 检查 mcelog_min.csv 格式:")
    df_mcelog = pd.read_csv(os.path.join(data_path, 'mcelog_min.csv'), nrows=5)
    print(f"   列名: {df_mcelog.columns.tolist()}")
    print(f"   前5行:")
    print(df_mcelog.head())
    
    # 3. 检查时间列格式
    print("\n3. 检查时间格式:")
    if 'error_time' in df_mcelog.columns:
        sample_time = df_mcelog['error_time'].iloc[0]
        print(f"   示例时间: '{sample_time}'")
        print(f"   时间类型: {type(sample_time)}")
        
        # 尝试解析时间
        try:
            # 检查年份
            parts = str(sample_time).split()
            if parts:
                date_part = parts[0]
                year = date_part.split('-')[0]
                print(f"   年份: {year}")
                if year == '0001':
                    print("   ⚠ 年份是0001，需要转换为2018")
                elif year == '2018':
                    print("   ✓ 年份已经是2018")
                else:
                    print(f"   ⚠ 年份是{year}，可能需要转换")
        except:
            pass
    
    # 4. 统计整个文件的时间范围
    print("\n4. 统计 mcelog_min.csv 时间范围:")
    try:
        # 读取所有error_time（只读取该列以节省内存）
        df_time = pd.read_csv(os.path.join(data_path, 'mcelog_min.csv'), usecols=['error_time'])
        print(f"   总记录数: {len(df_time):,}")
        
        # 显示前10个不同的时间
        unique_times = df_time['error_time'].dropna().unique()[:10]
        print(f"   前10个不同的时间示例:")
        for i, t in enumerate(unique_times[:5], 1):
            print(f"     {i}. {t}")
        
        # 尝试转换并找最小最大值
        def parse_time(t):
            try:
                t_str = str(t)
                # 将0001替换为2018
                if t_str.startswith('0001'):
                    t_str = '2018' + t_str[4:]
                return pd.to_datetime(t_str)
            except:
                return None
        
        parsed_times = [parse_time(t) for t in df_time['error_time'].dropna().iloc[:1000]]
        parsed_times = [t for t in parsed_times if t is not None]
        
        if parsed_times:
            print(f"   时间范围（前1000条）: {min(parsed_times)} 到 {max(parsed_times)}")
    except Exception as e:
        print(f"   读取失败: {e}")
    
    # 5. 检查目标时间范围内的数据
    print("\n5. 检查目标时间范围 (2018-01-17 09:55:00 开始):")
    start_time = datetime.datetime(2018, 1, 17, 9, 55, 0)
    end_time = datetime.datetime(2018, 1, 17, 10, 55, 0)  # 1小时后
    
    print(f"   目标范围: {start_time} 到 {end_time}")
    
    try:
        # 读取并转换时间
        df_sample = pd.read_csv(os.path.join(data_path, 'mcelog_min.csv'), nrows=10000)
        
        # 转换时间
        def convert_time(t):
            try:
                t_str = str(t)
                if t_str.startswith('0001'):
                    t_str = '2018' + t_str[4:]
                return pd.to_datetime(t_str)
            except:
                return None
        
        df_sample['datetime'] = df_sample['error_time'].apply(convert_time)
        df_sample = df_sample.dropna(subset=['datetime'])
        
        # 筛选时间范围
        mask = (df_sample['datetime'] >= start_time) & (df_sample['datetime'] <= end_time)
        filtered = df_sample[mask]
        
        print(f"   检查前10000条记录:")
        print(f"     有效时间记录: {len(df_sample)}")
        print(f"     在目标范围内: {len(filtered)}")
        
        if len(filtered) > 0:
            print(f"     ✓ 找到数据！示例:")
            print(filtered[['sid', 'error_time', 'datetime']].head())
        else:
            print(f"     ✗ 在前10000条中未找到目标时间范围内的数据")
            
            # 显示实际的时间分布
            if len(df_sample) > 0:
                print(f"     实际时间范围: {df_sample['datetime'].min()} 到 {df_sample['datetime'].max()}")
                print(f"     建议调整 start_time 到数据实际存在的时间范围")
    
    except Exception as e:
        print(f"   检查失败: {e}")
    
    # 6. 检查 inventory_min.csv
    print("\n6. 检查 inventory_min.csv:")
    try:
        df_inv = pd.read_csv(os.path.join(data_path, 'inventory_min.csv'), nrows=5)
        print(f"   列名: {df_inv.columns.tolist()}")
        print(f"   sid示例: {df_inv['sid'].tolist() if 'sid' in df_inv.columns else '无sid列'}")
        print(f"   总记录数: {pd.read_csv(os.path.join(data_path, 'inventory_min.csv')).shape[0]:,}")
    except Exception as e:
        print(f"   读取失败: {e}")
    
    # 7. 检查 trouble_tickets_min.csv
    print("\n7. 检查 trouble_tickets_min.csv:")
    try:
        df_ticket = pd.read_csv(os.path.join(data_path, 'trouble_tickets_min.csv'), nrows=5)
        print(f"   列名: {df_ticket.columns.tolist()}")
        if 'failed_time' in df_ticket.columns:
            print(f"   failed_time示例: {df_ticket['failed_time'].tolist()}")
        print(f"   总记录数: {pd.read_csv(os.path.join(data_path, 'trouble_tickets_min.csv')).shape[0]:,}")
    except Exception as e:
        print(f"   读取失败: {e}")
    
    print("\n" + "=" * 60)
    print("诊断完成")
    print("=" * 60)

if __name__ == "__main__":
    diagnose_data()