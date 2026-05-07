import sys
import datetime
import getopt
import pandas as pd
import os
import multiprocessing

from utils.memory import MemoryStreamProcessor
from utils.arff import Arff


def get_optimal_num_cores():
    """
    获取最优的并行处理核心数
    最多使用 (总核心数 - 8)，但至少保留1个核心
    """
    total_cores = multiprocessing.cpu_count()
    # 保留8个核心给系统和IO操作
    optimal_cores = max(1, total_cores - 8)
    return total_cores, optimal_cores


def parse_arguments(argv):
    """解析命令行参数"""
    data_path = "./data/"
    date_format = "%Y-%m-%d %H:%M:%S"
    start_date = "2018-01-12 22:00:00"
    window_size = 12
    server_filter = []
    columns = []
    features = []
    label = "failure_type"
    forget_type = "sliding"
    dropna = False
    negative_window_size = 6
    label_hours = 7 * 24
    bl_transfer = False
    output_format = "arff"
    train_path = "./pyloader/train_arff/"
    test_path = None
    iter_windows = 864
    use_multiclass = True
    num_cores = None
    
    try:
        opts, args = getopt.getopt(argv, "d:s:w:p:t:o:",
                                   ["data_path=", "date_format=", "start_date=",
                                    "window_size=", "server_filter=", "columns=",
                                    "features=", "label=", "forget_type=",
                                    "dropna=", "negative_window_size=",
                                    "label_hours=", "bl_transfer=",
                                    "output_format=", "train_path=", "test_path=",
                                    "iter_windows=", "use_multiclass=",
                                    "num_cores="])
    except getopt.GetoptError:
        print("参数解析错误")
        sys.exit(2)
    
    for opt, arg in opts:
        if opt == "--data_path":
            data_path = arg
        elif opt == "--date_format":
            date_format = arg
        elif opt == "--start_date":
            start_date = arg
        elif opt == "--window_size":
            window_size = int(arg)
        elif opt == "--server_filter":
            server_filter = arg.split(',')
        elif opt == "--columns":
            columns = arg.split(',')
        elif opt == "--features":
            features = arg.split(',')
        elif opt == "--label":
            label = arg
        elif opt == "--forget_type":
            forget_type = arg
        elif opt == "--dropna":
            dropna = arg.lower() == 'true'
        elif opt == "--negative_window_size":
            negative_window_size = int(arg)
        elif opt == "--label_hours":
            label_hours = int(arg)
        elif opt == "--bl_transfer":
            bl_transfer = arg.lower() == 'true'
        elif opt == "--output_format":
            output_format = arg
        elif opt == "--train_path":
            train_path = arg
        elif opt == "--test_path":
            test_path = arg
        elif opt == "--iter_windows":
            iter_windows = int(arg)
        elif opt == "--use_multiclass":
            use_multiclass = arg.lower() == 'true'
        elif opt == "--num_cores":
            num_cores = int(arg)
    
    return {
        'data_path': data_path,
        'date_format': date_format,
        'start_date': start_date,
        'window_size': window_size,
        'server_filter': server_filter,
        'columns': columns,
        'features': features,
        'label': label,
        'forget_type': forget_type,
        'dropna': dropna,
        'negative_window_size': negative_window_size,
        'label_hours': label_hours,
        'bl_transfer': bl_transfer,
        'output_format': output_format,
        'train_path': train_path,
        'test_path': test_path,
        'iter_windows': iter_windows,
        'use_multiclass': use_multiclass,
        'num_cores': num_cores
    }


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
        output_format="arff",
        train_path="./train_arff/",
        test_path=None,
        iter_windows=864,
        use_multiclass=True,
        num_cores=None):

    """处理内存数据的主函数"""

    # 获取系统核心数和最优核心数
    total_cores, optimal_cores = get_optimal_num_cores()
    
    # 设置并行核心数
    if num_cores is None:
        num_cores = optimal_cores
    else:
        # 不能超过 (total_cores - 8)
        max_allowed = max(1, total_cores - 8)
        if num_cores > max_allowed:
            print(f"警告: 请求使用 {num_cores} 个核心，但系统建议最多使用 {max_allowed} 个核心")
            print(f"已自动调整为 {max_allowed} 个核心")
            num_cores = max_allowed
    
    print(f"系统检测到 {total_cores} 个CPU核心")
    print(f"保留 8 个核心给系统和其他进程")
    print(f"实际使用 {num_cores} 个核心进行并行处理")
    
    os.makedirs(train_path, exist_ok=True)

    if test_path:
        os.makedirs(test_path, exist_ok=True)

    if output_format == "arff":
        arff = Arff(bl_regression=False)

    print("开始处理内存数据...")
    print("开始时间: {}".format(start_date))

    safe_window_size = min(window_size, 144)
    safe_iter_windows = min(iter_windows, 864)

    print("使用安全参数: 窗口大小={}, 迭代窗口={}".format(
        safe_window_size,
        safe_iter_windows
    ))

    # 解析开始时间
    if isinstance(start_date, str):
        start_date = datetime.datetime.strptime(start_date, date_format)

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
            label_hours=label_hours,
            bl_transfer=bl_transfer,
            date_format=date_format,
            num_cores=num_cores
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
            label_hours=label_hours,
            bl_transfer=bl_transfer,
            date_format=date_format,
            num_cores=min(num_cores, 4)
        )

    if not bl_transfer:
        processor.buffering()

        try:
            fname = "initial_data"
            features_data = processor.get_labeled_features(use_multiclass=use_multiclass)
            print(f"特征数据形状: {features_data.shape if not features_data.empty else 'Empty'}")
            print(f"特征数据列: {features_data.columns.tolist() if not features_data.empty else 'None'}")
            if not features_data.empty:
                if output_format == "arff":
                    arff.dump(fname, features_data, os.path.join(train_path, fname + ".arff"))
                elif output_format == "csv":
                    features_data.to_csv(os.path.join(train_path, fname + ".csv"), index=False)

                print("初始数据处理完成，保存 {} 条记录".format(len(features_data)))
                
                # 打印初始数据的标签分布
                if use_multiclass and 'failure_type' in features_data.columns:
                    print("初始数据标签分布:")
                    dist = features_data['failure_type'].value_counts().sort_index()
                    for label_type, count in dist.items():
                        print(f"  类型 {label_type}: {count} 条 ({count/len(features_data)*100:.2f}%)")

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
            features_data = processor.get_labeled_features(use_multiclass=use_multiclass)

            if not features_data.empty:
                if output_format == "arff":
                    arff.dump(fname, features_data, os.path.join(train_path, fname + ".arff"))
                elif output_format == "csv":
                    features_data.to_csv(os.path.join(train_path, fname + ".csv"), index=False)
                print("训练数据保存完成")
        except Exception as e:
            print("保存训练数据失败: {}".format(e))

    for window_num in range(safe_iter_windows):
        try:
            processor.update_data()
            print(f"[DEBUG] 窗口 {window_num+1}, 当前时间: {processor.cur_date}")

            fname = "window_{}".format(window_num + 1)
            features_data = processor.get_labeled_features(use_multiclass=use_multiclass)

            if not features_data.empty:
                # 根据标签列决定输出
                if use_multiclass:
                    # 统计标签分布
                    label_counts = features_data['failure_type'].value_counts().sort_index()
                    print(f"窗口 {window_num + 1}: 共 {len(features_data)} 条记录")
                    print(f"  标签分布 - 类型0(正常): {label_counts.get(0, 0)}")
                    print(f"              类型1: {label_counts.get(1, 0)}")
                    print(f"              类型2: {label_counts.get(2, 0)}")
                    print(f"              类型3: {label_counts.get(3, 0)}")
                
                if output_format == "arff":
                    arff.dump(fname, features_data, os.path.join(train_path, fname + ".arff"))
                elif output_format == "csv":
                    features_data.to_csv(os.path.join(train_path, fname + ".csv"), index=False)

                print("处理窗口 {}, 保存 {} 条记录".format(window_num + 1, len(features_data)))

        except Exception as e:
            print("处理窗口 {} 失败: {}".format(window_num + 1, e))
            import traceback
            traceback.print_exc()
            continue

        if (window_num + 1) % 12 == 0:
            print("已处理 {} 个5分钟窗口".format(window_num + 1))

    print("数据处理完成！")
    print("输出目录: {}".format(train_path))


def main(argv):
    """主函数"""
    config = parse_arguments(argv)
    
    # 确保 label_hours 有默认值
    if config['label_hours'] is None:
        config['label_hours'] = 7 * 24
    
    process_memory_data(**config)


if __name__ == "__main__":
    main(sys.argv[1:])