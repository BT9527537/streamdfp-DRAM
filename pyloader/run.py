import sys
import datetime
import getopt
import pandas as pd
import os
from utils.memory import MemoryStreamProcessor
from utils.arff import Arff


def process_memory_data(data_path, date_format, start_date, window_size, 
                       server_filter, columns, features, label, forget_type, 
                       dropna=False, negative_window_size=6, label_days=None, 
                       bl_transfer=False, output_format="csv", 
                       train_path="./train/", test_path=None, iter_windows=288):
    """
    处理内存数据的主函数
    """
    # 确保输出目录存在
    os.makedirs(train_path, exist_ok=True)
    if test_path:
        os.makedirs(test_path, exist_ok=True)
    
    if output_format == "arff":
        arff = Arff(bl_regression=False)
    
    print("开始处理内存数据...")
    print("开始时间: {}".format(start_date))
    
    # 限制窗口大小，避免时间溢出
    safe_window_size = min(window_size, 144)  # 最大12小时窗口
    safe_iter_windows = min(iter_windows, 288)  # 最大处理24小时数据
    
    print("使用安全参数: 窗口大小={}, 迭代窗口={}".format(safe_window_size, safe_iter_windows))

    # 创建内存流处理器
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
            label_days=label_days,
            bl_transfer=bl_transfer,
            date_format=date_format
        )
    except Exception as e:
        print("创建处理器失败: {}".format(e))
        print("尝试使用更小的参数...")
        # 尝试更小的参数
        processor = MemoryStreamProcessor(
            data_path=data_path,
            cur_date=start_date,
            window_size=min(window_size, 12),  # 1小时
            server_filter=server_filter,
            columns=columns,
            features=features,
            label=label,
            forget_type=forget_type,
            dropna=dropna,
            delay=False,
            negative_window_size=min(negative_window_size, 12),
            label_days=label_days,
            bl_transfer=bl_transfer,
            date_format=date_format
        )
    
    # 初始缓冲（非迁移学习模式）
    if not bl_transfer:
        processor.buffering()
        
        # 保存初始数据
        try:
            fname = "initial_data"
            features_data = processor.get_labeled_features()
            
            if not features_data.empty:
                if output_format == "arff":
                    arff.dump(fname, features_data, os.path.join(train_path, fname + ".arff"))
                elif output_format == "csv":
                    features_data.to_csv(os.path.join(train_path, fname + ".csv"), index=False)
                
                print("初始数据处理完成，保存 {} 条记录".format(len(features_data)))
            else:
                print("初始数据为空")
                
        except Exception as e:
            print("保存初始数据失败: {}".format(e))
    
    else:
        # 迁移学习模式
        print("迁移学习模式，处理初始窗口...")
        
        # 处理初始窗口
        for i in range(min(window_size, 12)):  # 最多处理12个窗口
            try:
                processor.update_data()
                print("处理窗口 {}".format(i+1))
            except Exception as e:
                print("处理窗口 {} 失败: {}".format(i+1, e))
                break
        
        # 保存最终训练数据
        try:
            fname = "transfer_data"
            features_data = processor.get_labeled_features()
            if not features_data.empty:
                if output_format == "arff":
                    arff.dump(fname, features_data, os.path.join(train_path, fname + ".arff"))
                elif output_format == "csv":
                    features_data.to_csv(os.path.join(train_path, fname + ".csv"), index=False)
                print("训练数据保存完成")
        except Exception as e:
            print("保存训练数据失败: {}".format(e))

    
    # 主处理循环
    for window_num in range(safe_iter_windows):
        try:
            processor.update_data()
            print(f"[DEBUG] 窗口 {window_num+1}, 当前时间: {processor.cur_date}")
            # 保存数据 - 每1个窗口保存一次
            if (window_num + 1) % 1 == 0:  # 每5分钟
                fname = "window_{}".format(window_num + 1)
                features_data = processor.get_labeled_features()
                
                if not features_data.empty:
                    if output_format == "arff":
                        arff.dump(fname, features_data, os.path.join(train_path, fname + ".arff"))
                    elif output_format == "csv":
                        features_data.to_csv(os.path.join(train_path, fname + ".csv"), index=False)
                    
                    print("处理窗口 {}, 保存 {} 条记录".format(window_num+1, len(features_data)))
        
        except Exception as e:
            print("处理窗口 {} 失败: {}".format(window_num+1, e))
            continue
        
        # 打印处理进度
        if (window_num + 1) % 12 == 0:  # 每12个窗口（1小时）打印一次
            print("已处理 {} 个5分钟窗口".format(window_num + 1))
    
    print("数据处理完成！总共尝试处理 {} 个5分钟窗口".format(safe_iter_windows))
    print("输出目录: {}".format(train_path))


def usage(arg):
    """使用说明"""
    print("Usage: {} [options]".format(arg))
    print("Options:")
    print("  -h, --help                  Show help information")
    print("  -s, --start_date DATE       Start datetime (format: YYYY-MM-DD HH:MM:SS)")
    print("  -p, --data_path PATH        Data directory path")
    print("  -r, --train_path PATH       Training data output path")
    print("  -e, --test_path PATH        Testing data output path")
    print("  -f, --file_format FORMAT    Output file format (arff or csv)")
    print("  -o, --option OPTIONS        Options (comma separated):")
    print("                              5: Transfer learning mode")
    print("  -i, --iter_windows NUM      Number of 5-minute windows to process")
    print("  -d, --servers SERVERS       Server list (comma separated)")
    print("  -t, --forget_type TYPE      Forget strategy (no or sliding)")
    print("  -w, --window_size NUM       Window size (number of 5-minute windows)")
    print("  -L, --negative_window NUM   Negative sample window size")
    print("  -a, --label_days NUM        Label days")
    print("  -F, --date_format FORMAT    Date format")


def get_parameters():
    """获取命令行参数"""
    # 默认参数
    str_start_date = "0001-01-01 00:00:00"
    date_format = "%Y-%m-%d %H:%M:%S"
    data_path = "./data/"
    train_path = "./train/"
    test_path = None
    bl_transfer = False
    
    output_format = "csv"
    iter_windows = 288  # 默认处理1天的数据 (288个5分钟窗口)
    servers = []  # 所有服务器
    features = []  # 自动生成特征，不需要指定
    label = ['failure']
    forget_type = "sliding"
    label_days = None
    window_size = 12  # 1小时 (12个5分钟窗口)
    negative_window_size = 144  # 12小时
    
    try:
        opts, args = getopt.getopt(
            sys.argv[1:], 
            "hs:p:r:e:f:o:i:d:t:w:L:a:F:",
            [
                "help", "start_date", "data_path", "train_path", "test_path", 
                "file_format", "option", "iter_windows", "servers", 
                "forget_type", "window_size", "negative_window", "label_days", 
                "date_format"
            ]
        )
    except getopt.GetoptError:
        usage(sys.argv[0])
        sys.exit(1)
    
    for opt, arg in opts:
        if opt in ("-h", "--help"):
            usage(sys.argv[0])
            sys.exit(0)
        elif opt in ("-s", "--start_date"):
            str_start_date = arg
        elif opt in ("-p", "--data_path"):
            data_path = arg
        elif opt in ("-r", "--train_path"):
            train_path = arg
        elif opt in ("-e", "--test_path"):
            test_path = arg
        elif opt in ("-f", "--file_format"):
            output_format = arg.lower()
        elif opt in ("-o", "--option"):
            options = arg.split(",")
            for op in options:
                op = int(op.strip())
                if op == 5:
                    bl_transfer = True
        elif opt in ("-i", "--iter_windows"):
            iter_windows = int(arg)
        elif opt in ("-d", "--servers"):
            servers = arg.split(",") if arg else []
        elif opt in ("-t", "--forget_type"):
            forget_type = arg.lower()
        elif opt in ("-w", "--window_size"):
            window_size = int(arg)
        elif opt in ("-L", "--negative_window"):
            negative_window_size = int(arg)
        elif opt in ("-a", "--label_days"):
            label_days = int(arg)
        elif opt in ("-F", "--date_format"):
            date_format = arg
    
    # 解析开始日期
    try:
        start_date = datetime.datetime.strptime(str_start_date, date_format)
    except ValueError:
        print("Error: Start date format incorrect, should be {}".format(date_format))
        sys.exit(1)
    
    # 设置默认列
    columns = ['sid', 'memoryid', 'rankid', 'bankid', 'row', 'col', 'error_type', 'error_time']
    
    return (start_date, data_path, date_format, window_size, servers, 
            columns, features, label, forget_type, False, negative_window_size, 
            label_days, bl_transfer, output_format, train_path, test_path, 
            iter_windows)


if __name__ == "__main__":
    # 获取参数
    params = get_parameters()
    
    # 运行数据处理
    process_memory_data(*params)