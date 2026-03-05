#!/usr/bin/env python3
"""
fix_arff_final.py - 彻底删除 timestamp 字段及其数据列
"""

import os
import re
from pathlib import Path

def remove_timestamp_completely(file_path):
    """
    完全删除 timestamp 字段和对应的数据列
    """
    print(f"Processing: {file_path}")
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    in_header = True
    timestamp_found = False
    data_lines = []
    
    # 第一遍：处理头部，收集数据行
    for line in lines:
        if line.strip().upper() == '@DATA':
            in_header = False
            new_lines.append('@DATA\n')
            continue
        
        if in_header:
            # 处理属性行
            if re.match(r'^@attribute\s+timestamp', line, re.IGNORECASE):
                timestamp_found = True
                print(f"  Removing: {line.strip()}")
                continue  # 跳过 timestamp 属性
            else:
                new_lines.append(line)
        else:
            # 收集数据行，稍后处理
            if line.strip() and not line.startswith('%'):
                data_lines.append(line.strip())
    
    if not timestamp_found:
        print(f"  No timestamp attribute found in {file_path}")
        return
    
    # 处理数据行：删除第一个字段
    for data_line in data_lines:
        # 按逗号分割，跳过第一个字段
        parts = data_line.split(',')
        if len(parts) > 1:
            # 删除第一个字段（timestamp）
            new_data = ','.join(parts[1:]) + '\n'
            new_lines.append(new_data)
    
    # 创建备份
    backup_path = file_path + '.bak3'
    os.rename(file_path, backup_path)
    print(f"  Backup created: {backup_path}")
    
    # 写入修改后的内容
    with open(file_path, 'w') as f:
        f.writelines(new_lines)
    
    print(f"  Successfully fixed: {file_path}")

def verify_arff_file(file_path):
    """验证 ARFF 文件格式"""
    print(f"\nVerifying: {file_path}")
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # 检查属性数量
    attr_count = 0
    data_start = None
    
    for i, line in enumerate(lines):
        if line.strip().upper() == '@DATA':
            data_start = i + 1
            break
        if line.strip().startswith('@attribute'):
            attr_count += 1
    
    print(f"  Number of attributes: {attr_count}")
    
    # 检查第一行数据
    if data_start and data_start < len(lines):
        first_data = lines[data_start].strip()
        fields = first_data.split(',')
        print(f"  First data row has {len(fields)} fields")
        print(f"  First few fields: {fields[:3]}")
        
        if len(fields) == attr_count:
            print("  ✓ Attribute count matches data fields")
        else:
            print(f"  ✗ Mismatch: {attr_count} attributes vs {len(fields)} data fields")

def main():
    """主函数"""
    data_dir = "./train_arff/"
    
    print("=" * 60)
    print("ARFF File Fixer - Remove Timestamp Column")
    print("=" * 60)
    
    # 修复所有文件
    data_path = Path(data_dir)
    arff_files = sorted(data_path.glob("window_*.arff"))
    
    if not arff_files:
        print(f"No window_*.arff files found in {data_dir}")
        return
    
    print(f"Found {len(arff_files)} ARFF files to process")
    
    for arff_file in arff_files:
        remove_timestamp_completely(str(arff_file))
    
    # 验证第一个文件
    first_file = data_path / "window_1.arff"
    if first_file.exists():
        verify_arff_file(str(first_file))
    
    print("\nAll files processed successfully!")

if __name__ == "__main__":
    main()