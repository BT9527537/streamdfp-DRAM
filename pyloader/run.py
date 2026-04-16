import sys
import datetime
import getopt
import pandas as pd
import os

from utils.memory import MemoryStreamProcessor
from utils.arff import Arff


def process_memory_data(
        data_path,
        date_format,
        start_date,
        window_size,
        server_filter,
        columns,
        features,
        label,
        forget_type,
        dropna=False,
        negative_window_size=6,
        label_hours=None,  
        bl_transfer=False,
        output_format="csv",
        train_path="./train/",
        test_path=None,
        iter_windows=288,
        use_multiclass=True,
        num_cores=None):# 指定CPU核心数

    """处理内存数据的主函数"""

    # 设置并行核心数
    if num_cores is None:
        import multiprocessing
        # 获取系统CPU核心数，减去2留出系统资源，但不超过16
        system_cores = multiprocessing.cpu_count()
        num_cores = max(1, system_cores - 2)
        # 限制最大核心数为16
        num_cores = min(num_cores, 16)
    print(f"系统检测到 {system_cores} 个CPU核心，使用 {num_cores} 个核心进行并行处理")
    
    os.makedirs(train_path, exist_ok=True)

    if test_path:
        os.makedirs(test_path, exist_ok=True)

    if output_format == "arff":
        arff = Arff(bl_regression=False)

    print("开始处理内存数据...")
    print("开始时间: {}".format(start_date))

    safe_window_size = min(window_size, 144)
    safe_iter_windows = min(iter_windows, 288)

    print("使用安全参数: 窗口大小={}, 迭代窗口={}".format(
        safe_window_size,
        safe_iter_windows
    ))

    try:
        processor = MemoryStreamProcessor(
            data_path=data_path,
            cur_date=start_date,
            window_size=safe_window_size,
            server_filter=server_filter,
            columns=columns,
            features=features,
            label=label,
            forget_type=forget_type,
            dropna=dropna,
            delay=False,
            negative_window_size=min(negative_window_size, 144),
            label_hours=label_hours,  # 已修改
            bl_transfer=bl_transfer,
            date_format=date_format,
            num_cores=num_cores  # 传递核心数
        )

    except Exception as e:

        print("创建处理器失败: {}".format(e))
        print("尝试使用更小的参数...")

        processor = MemoryStreamProcessor(
            data_path=data_path,
            cur_date=start_date,
            window_size=min(window_size, 12),
            server_filter=server_filter,
            columns=columns,
            features=features,
            label=label,
            forget_type=forget_type,
            dropna=dropna,
            delay=False,
            negative_window_size=min(negative_window_size, 12),
            label_hours=label_hours,  # 已修改
            bl_transfer=bl_transfer,
            date_format=date_format,
            num_cores=num_cores  # 传递核心数
        )

    if not bl_transfer:

        processor.buffering()

        try:
            fname = "initial_data"

            features_data = processor.get_labeled_features()

            if not features_data.empty:

                if output_format == "arff":
                    arff.dump(
                        fname,
                        features_data,
                        os.path.join(train_path, fname + ".arff")
                    )

                elif output_format == "csv":
                    features_data.to_csv(
                        os.path.join(train_path, fname + ".csv"),
                        index=False
                    )

                print("初始数据处理完成，保存 {} 条记录".format(len(features_data)))

            else:
                print("初始数据为空")

        except Exception as e:
            print("保存初始数据失败: {}".format(e))

    else:

        print("迁移学习模式，处理初始窗口...")

        for i in range(min(window_size, 12)):

            try:
                processor.update_data()
                print("处理窗口 {}".format(i + 1))

            except Exception as e:
                print("处理窗口 {} 失败: {}".format(i + 1, e))
                break

        try:

            fname = "transfer_data"
            features_data = processor.get_labeled_features()

            if not features_data.empty:

                if output_format == "arff":
                    arff.dump(
                        fname,
                        features_data,
                        os.path.join(train_path, fname + ".arff")
                    )

                elif output_format == "csv":
                    features_data.to_csv(
                        os.path.join(train_path, fname + ".csv"),
                        index=False
                    )

                print("训练数据保存完成")

        except Exception as e:
            print("保存训练数据失败: {}".format(e))

    for window_num in range(safe_iter_windows):

        try:

            processor.update_data()

            print(f"[DEBUG] 窗口 {window_num+1}, 当前时间: {processor.cur_date}")

            if (window_num + 1) % 1 == 0:

                fname = "window_{}".format(window_num + 1)

                features_data = processor.get_labeled_features(use_multiclass=use_multiclass)

                if not features_data.empty:
                    # 根据标签列决定输出
                    if use_multiclass:
                        print("窗口 {}: 故障分布 - 类型0: {}, 类型1: {}, 类型2: {}, 类型3: {}".format(
                            window_num + 1,
                            len(features_data[features_data['failure_type'] == 0]),
                            len(features_data[features_data['failure_type'] == 1]),
                            len(features_data[features_data['failure_type'] == 2]),
                            len(features_data[features_data['failure_type'] == 3])
                        ))
                    if output_format == "arff":
                        arff.dump(
                            fname,
                            features_data,
                            os.path.join(train_path, fname + ".arff")
                        )

                    elif output_format == "csv":
                        features_data.to_csv(
                            os.path.join(train_path, fname + ".csv"),
                            index=False
                        )

                    print(
                        "处理窗口 {}, 保存 {} 条记录".format(
                            window_num + 1,
                            len(features_data)
                        )
                    )

        except Exception as e:

            print("处理窗口 {} 失败: {}".format(window_num + 1, e))
            continue

        if (window_num + 1) % 12 == 0:
            print("已处理 {} 个5分钟窗口".format(window_num + 1))

    print("数据处理完成！")
    print("输出目录: {}".format(train_path))