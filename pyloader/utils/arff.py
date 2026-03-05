import pandas as pd
import numpy as np


class Arff:
    """ARFF文件处理器（适配内存数据）"""
    
    def __init__(self, bl_regression=False):
        self.bl_regression = bl_regression
    
    def dump(self, filename, data, filepath):
        """将数据保存为ARFF格式"""
        if data.empty:
            print(f"警告: 数据为空，跳过保存 {filepath}")
            return
        
        with open(filepath, 'w') as f:
            # 写入关系名
            f.write(f'@relation {filename}\n\n')
            
            # 写入属性
            for column in data.columns:
                attr_type = self._get_attribute_type(data[column])
                f.write(f'@attribute {column} {attr_type}\n')
            
            # 写入数据
            f.write('\n@data\n')
            
            for idx, row in data.iterrows():
                row_str = ','.join([self._format_value(val) for val in row.values])
                f.write(f'{row_str}\n')
    
    def _get_attribute_type(self, series):
        """获取属性的数据类型"""
        dtype = series.dtype
        
        if dtype == 'object':
            unique_values = series.dropna().unique()
            if len(unique_values) <= 10:  # 分类变量
                return '{' + ','.join(sorted([str(v) for v in unique_values])) + '}'
            else:
                return 'string'
        elif np.issubdtype(dtype, np.integer):
            return 'integer'
        elif np.issubdtype(dtype, np.floating):
            return 'real'
        elif np.issubdtype(dtype, np.datetime64):
            return 'string'
        else:
            return 'string'
    
    def _format_value(self, value):
        """格式化值"""
        if pd.isna(value):
            return '?'
        elif isinstance(value, str):
            # 转义特殊字符
            if any(c in value for c in [',', "'", '"', '%', '\\']):
                return f"'{value}'"
            else:
                return value
        elif isinstance(value, (int, np.integer)):
            return str(value)
        elif isinstance(value, (float, np.floating)):
            return f"{value:.6f}"
        elif isinstance(value, pd.Timestamp):
            return value.strftime('%Y-%m-%d %H:%M:%S')
        else:
            return str(value)

