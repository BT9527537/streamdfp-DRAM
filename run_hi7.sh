#!/bin/bash

# ========== 配置参数 ==========
TRAIN_PATH="./pyloader/train_arff/"   # 包含 window_1.arff, window_2.arff, ...
TEST_PATH="./pyloader/train_arff/"     # 与 TRAIN_PATH 相同（流式场景）
TOTAL_WINDOWS=288                                     # 总窗口数（例如 288 个 5 分钟窗口 = 24 小时）
NUM_JOBS=-1
ENSEMBLE_SIZE=30
GRACE_PERIOD=50
SPLIT_CONFIDENCE=1e-7
VALIDATION_WINDOW=30

CLF_NAME="meta.AdaptiveRandomForest"
REPORT_DIR="hi7_example/"

# ========== 创建报告目录 ==========
if [ ! -d "${REPORT_DIR}" ]; then
    mkdir -p "${REPORT_DIR}"
fi

# ========== 其他超参 ==========
DRIFT_DELTA=1e-5
WARNING_DELTA=1e-4
DOWN_SAMPLE=10
LAMBDA=6
SEED=1
RES_NAME="memory_failure_result.txt"
PATH_REPORT="${REPORT_DIR}${RES_NAME}"
TIME_PATH="${REPORT_DIR}time_${RES_NAME}"

# ========== 构造命令 ==========
# 注意：不再传 -s (start date)，因为现在按 window_N.arff 加载
CMD="java -cp simulate/target/simulate-2019.01.0-SNAPSHOT.jar:moa/target/moa-2019.01.0-SNAPSHOT.jar \
  simulate.Simulate \
  -i ${TOTAL_WINDOWS} \
  -p ${TRAIN_PATH} \
  -t ${TEST_PATH} \
  -a \"(${CLF_NAME} -a ${LAMBDA} -s ${ENSEMBLE_SIZE} \
      -l (ARFHoeffdingTree -g ${GRACE_PERIOD} -c ${SPLIT_CONFIDENCE}) \
      -j ${NUM_JOBS} \
      -x (ADWINChangeDetector -a ${DRIFT_DELTA}) \
      -p (ADWINChangeDetector -a ${WARNING_DELTA}))\" \
  -D ${DOWN_SAMPLE} \
  -V ${VALIDATION_WINDOW} \
  -r ${SEED}"

# ========== 执行 ==========
echo "Running command:"
echo "$CMD"
echo "Output will be saved to: $PATH_REPORT"

# 执行并重定向 stdout 到报告文件，stderr（含 time）追加到时间日志
(time eval "$CMD") > "$PATH_REPORT" 2>> "$TIME_PATH"

echo "Done. Results in $PATH_REPORT"