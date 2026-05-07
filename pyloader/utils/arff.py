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

        data = data.copy()

        # 删除 failure（二分类标签）
        if 'failure' in data.columns:
            data = data.drop(columns=['failure'])
            print("  [INFO] 删除冗余列 'failure'")

        # =========================
        # ⭐ 核心修改：强制 failure_type 为类别
        # =========================
        if 'failure_type' in data.columns:
            data['failure_type'] = data['failure_type'].astype(int)

        # =========================
        # ⭐ 强制 MOA识别为分类标签（关键修复）
        # =========================
        if 'failure_type' in data.columns:
            data['failure_type'] = data['failure_type'].astype(str)

        with open(filepath, 'w', encoding='utf-8') as f:

            f.write(f'@relation {filename}\n\n')

            for column in data.columns:
                attr_type = self._get_attribute_type(data[column], column)
                f.write(f'@attribute {column} {attr_type}\n')

            f.write('\n@data\n')

            for _, row in data.iterrows():
                row_str = ','.join([
                    self._format_value(val, column)
                    for column, val in zip(data.columns, row.values)
                ])
                f.write(row_str + '\n')

    def _get_attribute_type(self, series, column_name=None):

        # =========================
        # ⭐ 修改点：failure_type → nominal class
        # =========================
        if column_name == 'failure_type':
            unique_vals = sorted(series.dropna().unique())
            return '{' + ','.join(unique_vals) + '}'

        if column_name in ['timestamp', 'sid']:
            unique_values = series.dropna().unique()
            processed_values = []

            for v in unique_values:
                v_str = str(v)
                v_str = v_str.replace(' ', '_').replace(':', '_')
                processed_values.append(v_str)

            return '{' + ','.join(sorted(processed_values)) + '}'

        dtype = series.dtype

        if dtype == 'object':
            unique_values = series.dropna().unique()

            if len(unique_values) <= 10:
                sorted_vals = sorted([str(v) for v in unique_values])
                return '{' + ','.join(sorted_vals) + '}'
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

        if pd.isna(value):
            return '?'

        # =========================
        # ⭐ failure_type 输出为枚举字符串
        # =========================
        if column_name == 'failure_type':
            return str(int(value))

        if column_name in ['timestamp', 'sid']:
            value_str = str(value)
            value_str = value_str.replace(' ', '_').replace(':', '_')
            return value_str

        elif isinstance(value, str):
            if any(c in value for c in [',', "'", '"', '%', '\\']):
                return f"'{value}'"
            return value

        elif isinstance(value, (int, np.integer)):
            return str(value)

        elif isinstance(value, (float, np.floating)):
            formatted = f"{value:.6f}".rstrip('0').rstrip('.')
            return formatted if formatted else '0'

        elif isinstance(value, pd.Timestamp):
            value_str = value.strftime('%Y-%m-%d_%H_%M_%S')
            return value_str

        else:
            return str(value)
