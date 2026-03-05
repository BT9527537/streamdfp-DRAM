package simulate;

import com.github.javacliparser.*;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import moa.classifiers.AbstractClassifier;
import com.yahoo.labs.samoa.instances.Instance;
import moa.classifiers.transfer.HomOTL;
import moa.core.ObjectRepository;
import moa.evaluation.BasicClassificationPerformanceEvaluator;
import moa.evaluation.BasicRegressionPerformanceEvaluator;
import moa.evaluation.LearningPerformanceEvaluator;
import moa.options.ClassOption;
import moa.tasks.TaskMonitor;
import moa.core.InstanceExample;

import java.text.ParseException;
import java.text.SimpleDateFormat;
import java.util.*;

public class Simulate extends AbstractPredict{
    public Date curDate;
    public String testPath;
    public String trainPath;
    public String fileName;
    public LearningPerformanceEvaluator globalEvaluator;
    public LearningPerformanceEvaluator localEvaluator;
    public AbstractClassifier scheme;
    public boolean blDelay;
    public Instances trainingData;
    public Instances testData;
    public int numClasses;
    public int iterations;
    public boolean blModelMeasurement;
    public double downSampleRatio;

    // Shujie added on Nov. 2
    public Date transferCurDate;
    public String targetTrainPath;
    public String targetTestPath;
    public String targetFileName;
    public Instances targetTrainingData;
    public Instances targetTestData;
    public int transferIterations;
    public AbstractClassifier transferScheme;
    public int positiveWindowSize;
    public double transferDownSampleRatio;

    public double threshold;

    private SimpleDateFormat dateFormat;

    // ===== 新增/修改成员变量 =====
    public static final int TRAIN_WINDOW = 10; // 训练窗口大小
    private int currentWindow = 0;             // 当前处理的窗口编号（从1开始）
    private Map<Integer, Instances> dataCache = new HashMap<>(); // 缓存已加载窗口

    public ClassOption abstractClassifierOption = new ClassOption("abstractClassifier", 'a',
            "Abstract Classifier", AbstractClassifier.class,
            "meta.AdaptiveRandomForest -l (ARFHoeffdingTree -g 50 -c 0.0000001) -s 30 -j -1");
    public StringOption testPathOption = new StringOption("testPath", 't', "Test data path.",
            "/home/shujiehan/MySoftwares/streamDFP/pyloader/test/");

    public StringOption trainingPathOption = new StringOption("trainingPath", 'p',
            "Training data path.", "/home/shujiehan/MySoftwares/streamDFP/pyloader/train/");

    public StringOption startDateOption = new StringOption("startDate", 's', "Start Date.",
            "2015-01-30");

    public IntOption iterationsOption = new IntOption("iterations", 'i', "number of iterations", 30);
    public IntOption cindexOption = new IntOption("cindex", 'c', "class index", 1);

    public FlagOption blDelayOption = new FlagOption("blDelay", 'd', "disable delay validation");

    public IntOption labelWindowOption = new IntOption("labelWindowSize", 'L',
            "label window size", 6);

    public IntOption validationWindowOption = new IntOption("validationWindowSize", 'V',
            "validation window size.", 30);

    public FloatOption downSampleRatioOption = new FloatOption("downSampleRatio", 'D',
            "down sampling ratio", 5);

    public IntOption randomSeedOption = new IntOption("randomSeed", 'r', "random seed", 1);

    public FlagOption modelMeasurementOption = new FlagOption("modelMeasurements", 'm',
            "enable model measurements");
    public FlagOption regressionOption = new FlagOption("regressionTask", 'g', "regression task");

    // Shujie added on Nov. 2
    public FlagOption transferOption = new FlagOption("transferLearningTask", 'T', "transfer learning task");
    public IntOption transferIterationsOption = new IntOption("transferIterations", 'I',
            "number of iterations for transfer learning", 30);
    public ClassOption transferClassifierOption = new ClassOption("transferClassifier", 'A',
            "Abstract Classifier", AbstractClassifier.class,
            "transfer.HomOTL -n (meta.AdaptiveRandomForest -l (ARFHoeffdingTree -g 50 -c 0.0000001)) -w 0.5");
    public FloatOption transferDownSampleRatioOption = new FloatOption("transferDownSampleRatio", 'O',
            "down sampling ratio for transfer learning", 5);

    public StringOption transferCurDateOption = new StringOption("transferCurDate", 'S',
            "Transfer learning start Date.", "2015-01-30");

    public StringOption targetTrainingPathOption = new StringOption("targetTrainingPath", 'x',
            "Training data path for the target domain in transfer learning task", "pyloader/target_train/");

    public StringOption targetTestPathOption = new StringOption("targetTestPath", 'y',
            "Test data path for the target domain in transfer learning task", "pyloader/target_test/");

    public IntOption positiveWindowSizeOption = new IntOption("positiveWindow", 'P',
            "Window size that buffers the positive samples.", 30);

    public FloatOption thresholdOption = new FloatOption("thresholdForPrediction", 'H',
            "Threshold for determining positive and negative class", 0.5, 0, 1);
    

    public Simulate () {
        super();
        prepareForUse();
    }

    public void init() throws Exception {
        Date startDate = new Date();
        this.dateFormat= new SimpleDateFormat("yyyy-MM-dd");
        String strStartDate = startDateOption.getValue();
        try {
            startDate = this.dateFormat.parse(strStartDate);
        } catch (ParseException e) {
            e.printStackTrace();
        }
        this.curDate = startDate;
        this.testPath = testPathOption.getValue();
        this.trainPath = trainingPathOption.getValue();
        this.fileName = strStartDate + ".arff";
        this.cindex = cindexOption.getValue();
        this.iterations = iterationsOption.getValue();
        this.threshold = thresholdOption.getValue();

        blDelayOption.set();
        this.blDelay = blDelayOption.isSet();
        this.blModelMeasurement = this.modelMeasurementOption.isSet();
        this.blRegression = this.regressionOption.isSet();
        this.blTransfer = this.transferOption.isSet(); // 这里设置 blTransfer

        this.numClasses = 2;
        this.scheme = (AbstractClassifier) ClassOption.cliStringToObject(
                this.abstractClassifierOption.getValueAsCLIString(), AbstractClassifier.class, null);

        this.randomSeed = this.randomSeedOption.getValue();
        this.scheme.prepareForUse();
        this.scheme.setRandomSeed(this.randomSeed);
        this.scheme.resetLearning();

        if (blRegression) {
            this.labelWindow = labelWindowOption.getValue(); // Fixed window size for regression
        }
        this.validationWindow = validationWindowOption.getValue();
        this.globalEvaluator = resetEvaluator();
        this.localEvaluator = resetEvaluator();

        this.downSampleRatio = downSampleRatioOption.getValue();
        this.keepDelayInstances = new HashMap<>();
        //注释掉按日期加载的代码
        //this.trainingData = load(trainPath + fileName, cindex); 
        // 暂时不设置模型上下文，等加载第一个窗口时再设置
        //InstancesHeader ih = new InstancesHeader(this.trainingData);
        //this.scheme.setModelContext(ih);
        // ===== 重要修改：在 if 外部声明 ih 变量 =====
        InstancesHeader ih = null;  // 声明变量，初始为 null
        this.samplingRandom = new Random(this.randomSeed);
        // 暂时不进行初始训练
        //updateModel(this.trainingData, this.scheme, this.downSampleRatio);

        this.blTransfer = this.transferOption.isSet();
        if (blTransfer) {
            this.targetTrainPath = targetTrainingPathOption.getValue();
            this.targetTestPath = targetTestPathOption.getValue();
            this.transferCurDate = this.dateFormat.parse(transferCurDateOption.getValue());
            this.targetFileName = this.dateFormat.format(transferCurDate) + ".arff";
            targetTestData = load(targetTestPath + targetFileName, cindex);
            this.transferIterations = transferIterationsOption.getValue();
            this.transferDownSampleRatio = transferDownSampleRatioOption.getValue();
            this.transferScheme = (AbstractClassifier) ClassOption.cliStringToObject(
                    this.transferClassifierOption.getValueAsCLIString(),
                    AbstractClassifier.class, null);
            this.positiveWindowSize = positiveWindowSizeOption.getValue();
            this.transferScheme.prepareForUse();
            this.transferScheme.setRandomSeed(this.randomSeed);
            this.transferScheme.resetLearning();
            ih = new InstancesHeader(this.targetTestData);
            this.transferScheme.setModelContext(ih);
        }
        else{
        // 不再加载 YYYY-MM-DD.arff
        // initial_data 将通过 loadData() 逐步加载 window_1, window_2, ...
        // trainingData 暂时不加载
        this.trainingData = null;
        this.testData = null;
        // 设置模型上下文：需从第一个窗口获取 header
        // 先不设置，等加载第一个窗口后再 setModelContext
        }
    }

    public LearningPerformanceEvaluator resetEvaluator() {
        if (blRegression) {
            return resetRegressionEvaluator();
        } else {
            return resetClassificationEvaluator();
        }
    }

    public BasicRegressionPerformanceEvaluator resetRegressionEvaluator() {
        BasicRegressionPerformanceEvaluator evaluator = new BasicRegressionPerformanceEvaluator();
        evaluator.setLabelWindowSize(labelWindow);
        return evaluator;
    }

    public BasicClassificationPerformanceEvaluator resetClassificationEvaluator () {
        BasicClassificationPerformanceEvaluator evaluator = new BasicClassificationPerformanceEvaluator();
        evaluator.reset(this.numClasses);
        evaluator.precisionRecallOutputOption.set();
        evaluator.precisionPerClassOption.set();
        evaluator.recallPerClassOption.set();
        evaluator.f1PerClassOption.set();
        evaluator.confusionMatrixOption.set();
        evaluator.falseAlarmOption.set();
        evaluator.setThreshold(threshold);
        return evaluator;
    }

    public void loadData() {
    if (this.blTransfer) {
        // 原有按日期加载逻辑（保持不变）
        curDate = new Date(curDate.getTime() + 1000*24*60*60);
        this.fileName = this.dateFormat.format(curDate) + ".arff";
        testData = load(testPath + fileName, cindex);
        trainingData = load(trainPath + fileName, cindex);
        return;
    }

    // >>>>> 非 transfer：按窗口加载 <<<<<
    currentWindow++; // 从1开始

    String fileName = "window_" + currentWindow + ".arff";
    try {
        Instances data = load(trainPath + fileName, cindex);
        if (data == null || data.numInstances() == 0) {
            System.err.println("Empty or missing: " + fileName);
            testData = null;
            trainingData = null;
            return;
        }
        testData = data;
        trainingData = data;
        dataCache.put(currentWindow, data);

        // 首次加载时设置 model context（仅一次）
        if (currentWindow == 1 && scheme.getModelContext() == null) {
            InstancesHeader ih = new InstancesHeader(data);
            scheme.setModelContext(ih);
            System.out.println("Model context set from window_1");
        }

    } catch (Exception e) {
        System.err.println("Failed to load " + fileName + ": " + e.getMessage());
        testData = null;
        trainingData = null;
    }
}

    // for transfer learning
    public void loadData(String domainOption, String dataOption) {
        if (domainOption.equals(SOURCE_DOMAIN)) {
            loadData();
        } else if (domainOption.equals(TARGET_DOMAIN)) {
            if (dataOption.equals(TEST)) {
                transferCurDate = new Date(transferCurDate.getTime() + 1000*24*60*60);
                this.targetFileName = this.dateFormat.format(transferCurDate) + ".arff";
                targetTestData = load(targetTestPath + targetFileName, cindex);
            } else if (dataOption.equals(TRAIN)) {
                targetTrainingData = load(targetTrainPath + targetFileName, cindex);
            } else if (dataOption.equals(TEST_TRAIN)) {
                transferCurDate = new Date(transferCurDate.getTime() + 1000*24*60*60);
                this.targetFileName = this.dateFormat.format(transferCurDate) + ".arff";
                targetTestData = load(targetTestPath + targetFileName, cindex);
                targetTrainingData = load(targetTrainPath + targetFileName, cindex);
            }
        }

    }

    public InspectionData delayEvaluate(AbstractClassifier scheme) {
        InspectionData result = new InspectionData();
        boolean report = false;
        Iterator it = keepDelayInstances.entrySet().iterator();
        List<String> popSN = new ArrayList<>();
        int index = 0;
        while(it.hasNext()) {
            HashMap.Entry pair = (HashMap.Entry) it.next();
            if (index == (keepDelayInstances.keySet().size() - 1)) report = true;
            List<Instance> instances = (List<Instance>) pair.getValue();
            assert (instances.size() <= this.validationWindow);
            if (blRegression) {
                ((BasicRegressionPerformanceEvaluator)globalEvaluator).addResultDelay(instances);
                ((BasicRegressionPerformanceEvaluator)localEvaluator).addResultDelay(instances);
            } else {
                ((BasicClassificationPerformanceEvaluator)globalEvaluator).addResultDelay(instances);
                ((BasicClassificationPerformanceEvaluator)localEvaluator).addResultDelay(instances);
            }
            if (report) {
                result = evaluateDelay(scheme, globalEvaluator, localEvaluator, index, this.blModelMeasurement);
            }
            ((LinkedList)instances).removeFirst();
            if (instances.size() == 0) {
                popSN.add((String) pair.getKey());
            }
            keepDelayInstances.put((String) pair.getKey(), instances);
            index ++;
        }
        for (String sn : popSN) {
            keepDelayInstances.remove(sn);
        }
        return result;
    }

    public InspectionData run() {
    if (this.blTransfer) {
        // 原有 transfer 逻辑（保持不变）
        InspectionData result = inspect(testData, globalEvaluator, localEvaluator, scheme, blDelay,
                validationWindow);
        updateModel(trainingData, scheme, downSampleRatio);
        return result;
    }

    // >>>>> 非 transfer：在线预测+训练 <<<<<
    InspectionData result = new InspectionData();

    if (testData == null || testData.numInstances() == 0) {
        return result;
    }

    // 初始阶段：累积前 TRAIN_WINDOW 个窗口
    if (currentWindow <= TRAIN_WINDOW) {
        if (currentWindow == TRAIN_WINDOW) {
            // 首次训练：用 window_1 ~ window_5
            Instances batch = mergeRecentWindows(TRAIN_WINDOW);
            // 添加详细调试信息
            System.out.println("Merged batch: " + (batch == null ? "null" : batch.numInstances() + " instances"));
            if (batch != null && batch.numInstances() != 0) {
                updateModel(batch, scheme, downSampleRatio);
                System.out.println("Model updated with " + batch.numInstances() + " instances");
            }else{
                System.err.println("Warning: No training data available for initial training");
            }
        }
        return result; // 前30窗口不预测
    }

    // === 从 window_31 开始：预测 → 评估 → 更新 ===

    // 1. 用当前模型预测当前窗口（testData）
    double maxProb = 0.0;
    for (int i = 0; i < testData.numInstances(); i++) {
    Instance inst = testData.instance(i);  // 获取第 i 个样本
    double[] votes = scheme.getVotesForInstance(inst);
    if (votes != null && votes.length >= 2) {
        double probFailure = votes[1];
        if (probFailure > maxProb) {
            maxProb = probFailure;
        }
    }
}

    // 2. 获取真实标签
    boolean hasTrueFailure = hasFailure(testData);

    // 3. 评估
    BasicClassificationPerformanceEvaluator eval = 
    (BasicClassificationPerformanceEvaluator) globalEvaluator;

for (int i = 0; i < testData.numInstances(); i++) {
    Instance inst = testData.instance(i);
    double[] votes = scheme.getVotesForInstance(inst);
    
    if (votes != null && votes.length >= numClasses) {
        InstanceExample example = new InstanceExample(inst); 
        eval.addResult(example, votes); // ✅ 正确调用
    }
}

    System.out.printf("Window %d: pred=%.4f, actual=%s\n", 
            currentWindow, maxProb, hasTrueFailure);

    // 4. 用当前窗口更新模型
    updateModel(testData, scheme, downSampleRatio);

    return result;
}
    //辅助方法 hasFailure()
    private boolean hasFailure(Instances data) {
    if (data == null || data.numInstances() == 0) {
        return false;
    }
    for (int i = 0; i < data.numInstances(); i++) {
        Instance inst = data.instance(i);
        if ((int) inst.classValue() == 1) {
            return true;
        }
    }
    return false;
}
    //mergeRecentWindows() 仅用于初始训练
    private Instances mergeRecentWindows(int n) {
    Instances merged = null;
    int start = Math.max(1, currentWindow - n + 1);
    System.out.println("Merging windows from " + start + " to " + currentWindow);
    for (int w = start; w <= currentWindow; w++) {
        Instances data = dataCache.get(w);
        if (data == null || data.numInstances() == 0) {
            System.out.println("Warning: Window " + w + " is empty or null");
            continue;
        }
        if (merged == null) {
            // 创建副本（包含 header 和所有实例）
            merged = new Instances(data);
            System.out.println("Added window " + w + " with " + data.numInstances() + " instances");
        } else {
            // 手动遍历 data 中的每个 Instance 并添加到 merged
            for (int i = 0; i < data.numInstances(); i++) {
                Instance inst = data.instance(i);
                merged.add(inst);
            }
            System.out.println("Added window " + w + " with " + data.numInstances() + " instances");
        }
    }
    // 如果 merged 仍为 null，返回一个空的 Instances（基于 testData 的结构）
    if (merged == null) {
        System.err.println("Error: No valid window data available to merge");
        // 返回一个空的 Instances 对象（需要有一个有效的 header）
        if (testData != null) {
            return new Instances(testData, 0); // 0 表示只复制结构，不复制数据
        } 
        return null;
    }
    System.out.println("Merged total: " + merged.numInstances() + " instances");
    return merged;
}

    // for transfer learning
    public InspectionData run(String domainOption, String operationOption) {
        InspectionData result = null;
        if (domainOption.equals(SOURCE_DOMAIN)) {
            updateModel(trainingData, scheme, downSampleRatio);
        } else if (domainOption.equals(TARGET_DOMAIN)) {
           if (operationOption.equals(TEST)) {
               // Since the target model is still not trained,
               // we use source model for prediction during the first positive window.
               result = inspect(targetTestData, globalEvaluator, localEvaluator, scheme, blDelay,
                       validationWindow);
           } else if (operationOption.equals(TRAIN)) {
               updateModel(targetTrainingData, transferScheme, transferDownSampleRatio);
           } else if (operationOption.equals(TEST_TRAIN)) {
               result = inspect(targetTestData, globalEvaluator, localEvaluator, transferScheme, blDelay,
                       validationWindow);
               updateModel(targetTrainingData, transferScheme, transferDownSampleRatio);
           }
        }
        return result;
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        return;
    }

    @Override
    public void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository){
        return;
    }

    public static void main (String args[]) throws Exception {
        String s = "Simulate ";
        for (int i = 0; i < args.length; i ++) {
            if (i < args.length - 1)
                s += (args[i] + " ");
            else s += args[i];
        }
        Simulate sim = (Simulate)ClassOption.cliStringToObject(s, Simulate.class, null);
        sim.init();
        if (sim.blTransfer) { //在线迁移方式
            // check overlap between the periods of source and target domain
            // Assumption: no target domain in warm-up period of source domain
            for (int i = 0; i < sim.validationWindow; i++) {
                sim.loadData();
                sim.run(sim.SOURCE_DOMAIN, null);
            }
            int idxSourceIterations = 0;
            while (idxSourceIterations < sim.iterations && sim.curDate.before(sim.transferCurDate)) {
                sim.loadData();
                sim.run(sim.SOURCE_DOMAIN, null);
                idxSourceIterations++;
            }
            sim.cleanKeepDelayInstances();
            sim.globalEvaluator = sim.resetEvaluator();
            InspectionData result;
            for (int i = 0; i < sim.positiveWindowSize - 1; i++) {
                sim.loadData(sim.TARGET_DOMAIN, sim.TEST);
                sim.run(sim.TARGET_DOMAIN, sim.TEST);
            }
            // initialize the target model
            sim.cleanKeepDelayInstances();
            sim.globalEvaluator = sim.resetEvaluator();
            ((HomOTL)sim.transferScheme).setOldClassifier(sim.scheme);
            sim.loadData(sim.TARGET_DOMAIN, sim.TRAIN);
            sim.run(sim.TARGET_DOMAIN, sim.TRAIN);

            // update the target model
            for (int i = 0; i < sim.validationWindow; i++) {
                if (idxSourceIterations < sim.iterations) {
                    // update the source model if it doesn't finish iterations
                    sim.loadData();
                    sim.run(sim.SOURCE_DOMAIN, null);
                    ((HomOTL)sim.transferScheme).setOldClassifier(sim.scheme);
                    idxSourceIterations++;
                }
                sim.loadData(sim.TARGET_DOMAIN, sim.TEST_TRAIN);
                sim.run(sim.TARGET_DOMAIN, sim.TEST_TRAIN);
            }

            sim.globalEvaluator = sim.resetEvaluator();
            for (int i = 0; i < sim.transferIterations; i++) {
                if (idxSourceIterations < sim.iterations) {
                    // update the source model if it doesn't finish iterations
                    sim.loadData();
                    sim.run();
                    ((HomOTL)sim.transferScheme).setOldClassifier(sim.scheme);
                    idxSourceIterations++;
                }
                sim.localEvaluator = sim.resetEvaluator();
                System.out.println(sim.dateFormat.format(sim.transferCurDate));
                sim.loadData(sim.TARGET_DOMAIN, sim.TEST_TRAIN);
                result = sim.delayEvaluate(sim.transferScheme);
                sim.run(sim.TARGET_DOMAIN, sim.TEST_TRAIN);
                System.out.println(result.toString());
                if (i == sim.transferIterations - 1) {
                    // let OS to do GC
                    System.exit(0);
                }
            }
        } else { //非在线迁移方式
            System.out.println("Starting window-based processing...");
            System.out.println("TRAIN_WINDOW = " + sim.TRAIN_WINDOW);
            System.out.println("Total iterations = " + sim.iterations);
            // 第一步：加载所有训练窗口并缓存
            System.out.println("\nStep 1: Loading training windows...");
            for (int i = 1; i <= sim.TRAIN_WINDOW; i++) {
                sim.loadData(); // 这会加载 window_i
                if (sim.testData == null) {
                    System.err.println("Failed to load window_" + i + ".arff");
                    System.exit(1);
                }
                System.out.println("Loaded window_" + i + " with " + sim.testData.numInstances() + " instances");
            }
        
            // 此时 currentWindow 应该等于 TRAIN_WINDOW
            System.out.println("\nCurrent window after loading: " + sim.currentWindow);
        
            // 第二步：执行首次训练
            System.out.println("\nStep 2: Performing initial training...");
            InspectionData trainResult = sim.run(); //  这里不会进行预测，只训练
            System.out.println("Initial training completed");
            
            // 第三步：处理剩余的窗口（预测 + 增量训练）
            System.out.println("\nStep 3: Processing remaining windows for prediction...");
            int windowsProcessed = 0;
            boolean hasPredictions = false;
        for (int i = sim.TRAIN_WINDOW + 1; i <= sim.iterations; i++) {
            sim.loadData(); // 加载下一个窗口
            
            if (sim.testData == null) {
                System.out.println("No more windows to process. Stopping at window_" + (i-1));
                break;
            }
            
            System.out.println("\n--- Processing window " + sim.currentWindow + " ---");
            System.out.println("Window has " + sim.testData.numInstances() + " instances");
            
            // 重置 localEvaluator 用于当前窗口的评估
            sim.localEvaluator = sim.resetEvaluator();
            
            // 执行预测和增量训练
            InspectionData result = sim.run();
            windowsProcessed++;
            hasPredictions = true;
            // 输出当前窗口的评估结果
            System.out.println("Window " + sim.currentWindow + " results:");
            // ===== 安全地获取评估结果 =====
            try {
                String evalResult = sim.globalEvaluator.toString();
                System.out.println(evalResult);
            } catch (ArrayIndexOutOfBoundsException e) {
                System.out.println("  (No evaluation data available yet)");
            }
        }
        
        System.out.println("\n=== Processing Complete ===");
        System.out.println("Total windows processed: " + windowsProcessed);
        // ===== 最后只打印一次，并添加异常保护 =====
        if (hasPredictions) {
            System.out.println("Final model state:");
            try {
                System.out.println(sim.globalEvaluator.toString());
            } catch (ArrayIndexOutOfBoundsException e) {
                System.out.println("No valid evaluation data collected during run.");
            }
        } else {
            System.out.println("No prediction windows were processed.");
        }
        
        System.exit(0);

        }
    }
}
