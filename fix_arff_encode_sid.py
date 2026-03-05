#!/usr/bin/env python3
"""
fix_arff_encode_sid.py - 将 sid 编码为数值
同时保留 timestamp 作为数值（转换为时间戳）
"""

import os
import re
from pathlib import Path
from datetime import datetime

def encode_sid_and_timestamp(file_path):
    """
    将 sid 编码为数值，将 timestamp 转换为时间戳数值
    """
    print(f"Processing: {file_path}")
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # 收集所有唯一的 sid
    sids = set()
    timestamps = set()
    data_lines = []
    in_data = False
    
    for line in lines:
        if line.strip().upper() == '@DATA':
            in_data = True
            continue
        
        if in_data and line.strip() and not line.startswith('%'):
            parts = line.strip().split(',')
            if len(parts) >= 2:
                timestamp = parts[0].strip()
                sid = parts[1].strip()
                timestamps.add(timestamp)
                sids.add(sid)
                data_lines.append(line.strip())
    
    # 创建 sid 到数值的映射
    sid_to_num = {sid: i+1 for i, sid in enumerate(sorted(sids))}
    
    # 创建时间戳到数值的映射（转换为Unix时间戳）
    def timestamp_to_num(timestamp_str):
        try:
            dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
            return int(dt.timestamp())
        except:
            return 0
    
    print(f"  Found {len(sids)} unique server IDs")
    print(f"  Found {len(timestamps)} unique timestamps")
    
    # 构建新文件
    new_lines = []
    new_lines.append("@relation window_1\n\n")
    
    # 修改属性声明
    new_lines.append("@attribute timestamp numeric\n")
    new_lines.append("@attribute sid numeric\n")
    
    # 保留其他属性
    for line in lines:
        if line.strip().startswith('@attribute'):
            if 'timestamp' not in line and 'sid' not in line:
                new_lines.append(line)
    
    new_lines.append("\n@data\n")
    
    # 处理数据行
    for data_line in data_lines:
        parts = data_line.split(',')
        if len(parts) >= 2:
            timestamp_str = parts[0].strip()
            sid_str = parts[1].strip()
            
            # 转换为数值
            timestamp_num = timestamp_to_num(timestamp_str)
            sid_num = sid_to_num[sid_str]
            
            # 构建新行
            new_parts = [str(timestamp_num), str(sid_num)] + parts[2:]
            new_lines.append(','.join(new_parts) + '\n')
    
    # 创建备份
    backup_path = file_path + '.bak6'
    os.rename(file_path, backup_path)
    print(f"  Backup created: {backup_path}")
    
    # 写入新文件
    with open(file_path, 'w') as f:
        f.writelines(new_lines)
    
    print(f"  Successfully fixed: {file_path}")
    return True

def fix_all_files(data_dir):
    """处理所有文件"""
    data_path = Path(data_dir)
    arff_files = sorted(data_path.glob("window_*.arff"))
    
    print(f"Found {len(arff_files)} ARFF files to process")
    
    for arff_file in arff_files:
        encode_sid_and_timestamp(str(arff_file))
    
    print("\nAll files processed!")

if __name__ == "__main__":
    data_dir = "./pyloader/train_arff/"
    fix_all_files(data_dir)