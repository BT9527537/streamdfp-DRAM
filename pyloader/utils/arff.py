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
                attr_type = self._get_attribute_type(data[column], column)
                f.write(f'@attribute {column} {attr_type}\n')

            # 写入数据
            f.write('\n@data\n')

            for idx, row in data.iterrows():
                row_str = ','.join([
                    self._format_value(val, column) for column, val in zip(data.columns, row.values)
                ])
                f.write(f'{row_str}\n')

    def _get_attribute_type(self, series, column_name=None):
        """获取属性的数据类型"""
        
        # timestamp 和 sid 强制作为 string 类型
        if column_name in ['timestamp', 'sid']:
            return 'string'

        dtype = series.dtype

        if dtype == 'object':

            unique_values = series.dropna().unique()

            if len(unique_values) <= 10:
                # 分类变量
                # 对分类值进行排序，并确保字符串格式正确
                sorted_vals = sorted([str(v) for v in unique_values])
                # 如果分类值包含特殊字符，用引号包裹
                formatted_vals = []
                for v in sorted_vals:
                    if any(c in v for c in [',', "'", '"', '%', '\\', ' ', ':']):
                        formatted_vals.append(f"'{v}'")
                    else:
                        formatted_vals.append(v)
                return '{' + ','.join(formatted_vals) + '}'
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

    def _format_value(self, value, column_name=None):
        """格式化值"""
        
        if pd.isna(value):
            return '?'
        
        # timestamp 和 sid 必须用单引号包裹（MOA要求）
        if column_name in ['timestamp', 'sid']:
            value_str = str(value)
            # 如果已经有引号，不重复添加
            if value_str.startswith("'") and value_str.endswith("'"):
                return value_str
            # 始终添加单引号（MOA要求string类型必须有引号）
            return f"'{value_str}'"

        elif isinstance(value, str):
            # 转义特殊字符
            if any(c in value for c in [',', "'", '"', '%', '\\']):
                return f"'{value}'"
            else:
                return value

        elif isinstance(value, (int, np.integer)):
            return str(value)

        elif isinstance(value, (float, np.floating)):
            # 保留6位小数，去掉末尾无意义的0
            formatted = f"{value:.6f}".rstrip('0').rstrip('.')
            return formatted if formatted else '0'

        elif isinstance(value, pd.Timestamp):
            return f"'{value.strftime('%Y-%m-%d %H:%M:%S')}'"

        else:
            value_str = str(value)
            # 如果包含特殊字符，加引号
            if any(c in value_str for c in [',', "'", '"', '%', '\\', ' ']):
                return f"'{value_str}'"
            return value_str
