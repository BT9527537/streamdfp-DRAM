package simulate;

import com.github.javacliparser.*;
import com.yahoo.labs.samoa.instances.*;
import moa.classifiers.AbstractClassifier;
import moa.core.Measurement;
import moa.evaluation.BasicClassificationPerformanceEvaluator;
import moa.options.ClassOption;

import java.text.SimpleDateFormat;
import java.util.*;

public class Simulate extends AbstractPredict {

    // ================= 参数 =================

    protected static final int WINDOW_MINUTES = 5;
    protected static final int PREDICTION_HORIZON = 12;
    protected static final int WARMUP_WINDOWS = 12;

    protected static final int NUM_CLASSES = 4;

    // 下采样比例（正常样本保留概率）
    protected static final double NEGATIVE_KEEP_PROB = 0.1;

    // ================= 数据 =================

    public Instances trainingData;
    public Instances testData;

    // ================= 模型 =================

    public AbstractClassifier scheme;
    public BasicClassificationPerformanceEvaluator evaluator;

    // ================= 时间 =================

    public Date curDate;

    private int windowIndex = 1;

    private SimpleDateFormat fmt =
            new SimpleDateFormat("yyyy-MM-dd_HH:mm:ss");

    // ================= 路径 =================

    public String trainPath;
    public String testPath;

    // ================= 四分类缓存 =================

    static class Prediction {

        Map<String, Integer> predMap =
                new HashMap<String, Integer>();

        Map<String, Integer> actualMap =
                new HashMap<String, Integer>();

        Date predictTime;
    }

    private Map<Integer, Prediction> predictionCache =
            new HashMap<Integer, Prediction>();

    // ================= Macro统计 =================

    private int[][] confusion =
            new int[NUM_CLASSES][NUM_CLASSES];

    // ================= 参数 =================

    public ClassOption learnerOption =
            new ClassOption(
                    "classifier",
                    'l',
                    "Classifier",
                    AbstractClassifier.class,
                    "meta.AdaptiveRandomForest"
            );

    public StringOption trainPathOption =
            new StringOption(
                    "train",
                    'p',
                    "train path",
                    "./pyloader/train_arff/"
            );

    public StringOption testPathOption =
            new StringOption(
                    "test",
                    't',
                    "test path",
                    "./pyloader/train_arff/"
            );

    public StringOption startDateOption =
            new StringOption(
                    "start",
                    's',
                    "start date",
                    "2018-01-12_23:05:00"
            );

    // ================= MOA required =================

    @Override
    public void prepareForUseImpl(
            moa.tasks.TaskMonitor monitor,
            moa.core.ObjectRepository repository) {

        try {
            init();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
    }

    // ================= 初始化 =================

    public void init() throws Exception {

        trainPath = trainPathOption.getValue();
        testPath = testPathOption.getValue();

        curDate =
                fmt.parse(startDateOption.getValue());

        scheme =
                (AbstractClassifier)
                        ClassOption.cliStringToObject(
                                learnerOption.getValueAsCLIString(),
                                AbstractClassifier.class,
                                null
                        );

        scheme.prepareForUse();
        scheme.resetLearning();

        evaluator =
                new BasicClassificationPerformanceEvaluator();

        evaluator.reset(NUM_CLASSES);

        System.out.println(
                "Start: " + fmt.format(curDate)
        );
    }

    // ================= 时间推进 =================

    private void nextWindow() {

        Calendar cal =
                Calendar.getInstance();

        cal.setTime(curDate);

        cal.add(Calendar.MINUTE,
                WINDOW_MINUTES);

        curDate = cal.getTime();

        windowIndex++;
    }

    // ================= load =================

    private void loadData() {

        String file =
                "window_" + windowIndex + ".arff";

        trainingData =
                load(trainPath + file, cindex);

        testData =
                load(testPath + file, cindex);

        // 修复failure_type索引
        trainingData.setClassIndex(
                trainingData.indexOf(trainingData.attribute("failure_type"))
        );

        testData.setClassIndex(
                testData.indexOf(trainingData.attribute("failure_type"))
        );
    }

    // ================= SID =================

    private String getSID(
            Instance inst,
            Instances data) {

        Attribute sidAttr =
                data.attribute("sid");

        int idx =
                data.indexOf(sidAttr);

        return sidAttr.value(
                (int) inst.value(idx)
        );
    }

    // ================= 删除 timestamp sid =================

    private Instance cleanInstance(
            Instance inst,
            Instances data) {

        Instances tmp =
                new Instances(data, 0);

        tmp.add(inst);

        int sidIdx =
                tmp.indexOf(tmp.attribute("sid"));

        int tsIdx =
                tmp.indexOf(tmp.attribute("timestamp"));

        int max =
                Math.max(sidIdx, tsIdx);

        int min =
                Math.min(sidIdx, tsIdx);

        tmp.deleteAttributeAt(max);
        tmp.deleteAttributeAt(min);

        // 修复class索引
        tmp.setClassIndex(
                tmp.indexOf(tmp.attribute("failure_type"))
        );

        return tmp.instance(0);
    }

    // ================= 预测 =================

    private void predict() {

        Prediction p =
                new Prediction();

        p.predictTime = curDate;

        System.out.println(
                "\n===== Window "
                        + windowIndex
                        + " Prediction ====="
        );

        for (int i = 0;
             i < testData.numInstances();
             i++) {

            Instance inst =
                    testData.instance(i);

            String sid =
                    getSID(inst, testData);

            Instance clean =
                    cleanInstance(inst, testData);

            double[] votes =
                    scheme.getVotesForInstance(clean);

            int pred = 0;

            if (votes.length > 0) {

                double max = votes[0];

                for (int k = 1;
                     k < votes.length;
                     k++) {

                    if (votes[k] > max) {

                        max = votes[k];
                        pred = k;
                    }
                }
            }

            // 防止越界
            if (pred >= NUM_CLASSES) {
                pred = 0;
            }

            int actual =
                    (int) clean.classValue();

            p.predMap.put(sid, pred);

            p.actualMap.put(sid, actual);

            System.out.println(
                    "window"
                            + windowIndex
                            + " "
                            + sid
                            + " Pred="
                            + pred
            );
        }

        predictionCache.put(
                windowIndex,
                p
        );
    }

    // ================= 下采样训练 =================

    private void train() {

        Random rand =
                new Random(1);

        for (int i = 0;
             i < trainingData.numInstances();
             i++) {

            Instance inst =
                    trainingData.instance(i);

            Instance clean =
                    cleanInstance(inst,
                            trainingData);

            int label =
                    (int) clean.classValue();

            // ===== 下采样 =====
            if (label == 0) {

                if (rand.nextDouble()
                        > NEGATIVE_KEEP_PROB) {

                    continue;
                }
            }

            scheme.trainOnInstance(clean);
        }
    }

    // ================= 四分类评估 =================

    private void evaluate() {

        int target =
                windowIndex
                        - PREDICTION_HORIZON;

        if (!predictionCache.containsKey(target)) {
            return;
        }

        Prediction p =
                predictionCache.get(target);

        System.out.println(
                "\n===== Evaluate Window "
                        + target
                        + " ====="
        );

        for (String sid :
                p.predMap.keySet()) {

            int pred =
                    p.predMap.get(sid);

            int actual =
                    p.actualMap.get(sid);

            System.out.println(
                    "window"
                            + windowIndex
                            + " "
                            + sid
                            + " true_type="
                            + actual
            );

            confusion[actual][pred]++;
        }
    }

    // ================= 输出macro指标 =================

    private void printMetrics() {

        double macroP = 0;
        double macroR = 0;
        double macroF1 = 0;

        System.out.println(
                "\n===== Per Class Metrics ====="
        );

        for (int c = 0;
             c < NUM_CLASSES;
             c++) {

            int TP =
                    confusion[c][c];

            int FP = 0;
            int FN = 0;

            for (int k = 0;
                 k < NUM_CLASSES;
                 k++) {

                if (k != c) {

                    FP += confusion[k][c];

                    FN += confusion[c][k];
                }
            }

            double precision =
                    TP + FP == 0
                            ? 0
                            : (double) TP
                            / (TP + FP);

            double recall =
                    TP + FN == 0
                            ? 0
                            : (double) TP
                            / (TP + FN);

            double f1 =
                    precision + recall == 0
                            ? 0
                            : 2 * precision * recall
                            / (precision + recall);

            macroP += precision;
            macroR += recall;
            macroF1 += f1;

            System.out.println(
                    "Class "
                            + c
                            + " Precision="
                            + precision
                            + " Recall="
                            + recall
                            + " F1="
                            + f1
            );
        }

        macroP /= NUM_CLASSES;
        macroR /= NUM_CLASSES;
        macroF1 /= NUM_CLASSES;

        System.out.println(
                "\n===== MACRO AVG ====="
        );

        System.out.println(
                "Macro Precision: "
                        + macroP
        );

        System.out.println(
                "Macro Recall: "
                        + macroR
        );

        System.out.println(
                "Macro F1: "
                        + macroF1
        );
    }

    // ================= 主流程 =================

    public void run() throws Exception {

        // warmup
        for (int i = 0;
             i < WARMUP_WINDOWS;
             i++) {

            loadData();

            train();

            nextWindow();
        }

        System.out.println(
                "\n===== Prediction Phase ====="
        );

        for (int i = 0;
             i < 24;
             i++) {

            loadData();

            predict();

            train();

            evaluate();

            nextWindow();
        }

        printMetrics();
    }

    // ================= main =================

    public static void main(String[] args)
            throws Exception {

        Simulate sim =
                new Simulate();

        sim.init();

        sim.run();
    }
}