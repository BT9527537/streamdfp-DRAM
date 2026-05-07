import pandas as pd
import datetime

# 检查 mcelog.csv
mcelog = pd.read_csv('./data/mcelog.csv')
print(f"mcelog 记录数: {len(mcelog)}")
print(f"时间范围: {mcelog['error_time'].min()} 到 {mcelog['error_time'].max()}")
print(f"唯一服务器数: {mcelog['sid'].nunique()}")

# 检查时间格式
print(f"时间格式示例: {mcelog['error_time'].iloc[0]}")

# 检查 2018-01-17 之后的数据
target_date = datetime.datetime(2018, 1, 17, 9, 55, 0)
mask = pd.to_datetime(mcelog['error_time']) >= target_date
print(f"2018-01-17 之后的数据量: {mask.sum()}")