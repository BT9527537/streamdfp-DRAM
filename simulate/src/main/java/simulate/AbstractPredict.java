package simulate;

import com.github.javacliparser.FloatOption;
import com.github.javacliparser.MultiChoiceOption;
import com.yahoo.labs.samoa.instances.Attribute;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;
import com.yahoo.labs.samoa.instances.Range;
import moa.classifiers.AbstractClassifier;
import moa.core.Example;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.core.MiscUtils;
import moa.evaluation.LearningPerformanceEvaluator;
import moa.options.AbstractOptionHandler;

import java.io.*;
import java.util.*;

public abstract class AbstractPredict extends AbstractOptionHandler {

    public static class InspectionData {

        /** the inspection point. */
        public int index = -1;

        /** the votes. */
        public double[] votes = new double[0];

        /** the global measurements. */
        public Measurement[] globalMeasurements = new Measurement[0];

        /** the local measurements. */
        public Measurement[] localMeasurements = new Measurement[0];

        /** the model measurements. */
        public Measurement[] modelMeasurements = new Measurement[0];

        /**
         * Returns the container data as string.
         *
         * @return		the string representation
         */
        @Override
        public String toString() {
            StringBuilder	result;
            int		i;

            result = new StringBuilder();

            result.append("Index " + index + "\n");

            result.append("Votes\n");
            for (i = 0; i < votes.length; i++)
                result.append("  " + i + ": " + doubleToString(votes[i], 8) + "\n");

            result.append("Global Measurements\n");
            for (Measurement m: globalMeasurements)
                result.append("  " + m.getName() + ": " + doubleToString(m.getValue(), 8) + "\n");

            result.append("Local Measurements\n");
            for (Measurement m: localMeasurements)
                result.append("  " + m.getName() + ": " + doubleToString(m.getValue(), 8) + "\n");

            result.append("Model measurements\n");
            for (Measurement m: modelMeasurements) {
                if (m.getName().indexOf("serialized") > -1)
                    continue;
                result.append("  " + m.getName() + ": " + doubleToString(m.getValue(), 8) + "\n");
            }

            return result.toString();
        }
    }

    public static String doubleToString(double value, int afterDecimalPoint) {
        StringBuilder 	builder;
        double 		temp;
        int 		dotPosition;
        int 		currentPos;
        long 		precisionValue;
        char		separator;

        temp = value * Math.pow(10.0, afterDecimalPoint);
        if (Math.abs(temp) < Long.MAX_VALUE) {
            precisionValue = 	(temp > 0) ? (long)(temp + 0.5)
                    : -(long)(Math.abs(temp) + 0.5);
            if (precisionValue == 0)
                builder = new StringBuilder(String.valueOf(0));
            else
                builder = new StringBuilder(String.valueOf(precisionValue));

            if (afterDecimalPoint == 0)
                return builder.toString();

            separator   = '.';
            dotPosition = builder.length() - afterDecimalPoint;
            while (((precisionValue < 0) && (dotPosition < 1)) || (dotPosition < 0)) {
                if (precisionValue < 0)
                    builder.insert(1, '0');
                else
                    builder.insert(0, '0');
                dotPosition++;
            }

            builder.insert(dotPosition, separator);

            if ((precisionValue < 0) && (builder.charAt(1) == separator))
                builder.insert(1, '0');
            else if (builder.charAt(0) == separator)
                builder.insert(0, '0');

            currentPos = builder.length() - 1;
            while ((currentPos > dotPosition) && (builder.charAt(currentPos) == '0'))
                builder.setCharAt(currentPos--, ' ');

            if (builder.charAt(currentPos) == separator)
                builder.setCharAt(currentPos, ' ');

            return builder.toString().trim();
        }
        return new String("" + value);
    }

    protected static final int ENSEMBLE = 0;
    protected static final int SINGLE_TREE = 1;
    protected static final int SINGLE_TREE_DOWN_SAMPLING = 2;
    // For transfer learning
    protected static final String SOURCE_DOMAIN = "source";
    protected static final String TARGET_DOMAIN = "target";
    protected static final String TEST = "test";
    protected static final String TRAIN = "train";
    protected static final String TEST_TRAIN = "test and train";

    // key: serial number; values: instances of the disk
    protected HashMap<String, List<Instance>> keepDelayInstances;
    public int cindex;
    protected Random samplingRandom;
    protected int randomSeed = 1;
    public boolean blRegression;
    public boolean blTransfer;

    public int validationWindow;
    public int labelWindow;

    public MultiChoiceOption learnerOption = new MultiChoiceOption("learner", 'l',
            "Ensembles or single tree?", new String[]{"ensemble", "single tree", "single tree with downsampling"},
            new String[]{"ensemble", "singleTree", "singleTreeDownSampling"}, 0);

    public FloatOption lambdaOption = new FloatOption("lambda", 'b', "lambda for oversampling positive class in single tree",
            6);
    // ========== 新增常量 ==========
    protected static final int NUM_CLASSES = 4;          // 四分类
    protected static final int WARMUP_WINDOWS = 12;      // 预热窗口数
    protected static final int PREDICTION_HORIZON = 12;  // 预测未来12个窗口（1小时）

    public void cleanKeepDelayInstances() {
        keepDelayInstances.clear();
    }

    protected void keep(Instance inst, int queueSize) {
        String sn = inst.getSerialNumber();
        List<Instance> insts = keepDelayInstances.get(sn);
        if (insts == null) insts = new LinkedList<Instance>();
        insts.add(inst);
        keepDelayInstances.put(sn, insts);
        assert (insts.size() <= queueSize);
    }

    protected Instances load(String filename, int classIndex) {
        Instances	result = null;

        try {
            File tmp = new File(filename);
            FileInputStream fileStream = new FileInputStream(tmp.getAbsolutePath());
            // 使用 InputStreamReader 并指定编码
            Reader reader=new BufferedReader(new InputStreamReader(fileStream));
            Range range = new Range("-1");
            result = new Instances(reader,range);
            result.setClassIndex(classIndex);
            
            // 读取数据时忽略格式错误
            try {
                while (result.readInstance(null));
            } catch (Exception e) {
                System.err.println("Error reading instance from: " + filename);
                System.err.println("Error details: " + e.getMessage());
                // 继续尝试读取下一条
            }
        } catch (Exception e) {
            System.err.println("Failed to load dataset: " + filename);
            e.printStackTrace();
            result = null;
        }
        return result;
    }

    public InspectionData evaluateDelay(AbstractClassifier scheme, LearningPerformanceEvaluator globalEvaluator,
                                        LearningPerformanceEvaluator localEvaluator,
                                        int index, boolean blModel) {
        InspectionData result = new InspectionData();
        result.index = index;
        result.globalMeasurements = globalEvaluator.getPerformanceMeasurements();
        result.localMeasurements = localEvaluator.getPerformanceMeasurements();
        if (blModel)
            result.modelMeasurements = scheme.getModelMeasurements();
        return result;
    }

    public void backtracking(Map<String, Double> failedSidToType) {
        if (failedSidToType.isEmpty()) return;
        
        Iterator<Map.Entry<String, List<Instance>>> it = keepDelayInstances.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<String, List<Instance>> entry = it.next();
            String sid = entry.getKey();
            if (failedSidToType.containsKey(sid)) {
                double faultType = failedSidToType.get(sid);
                List<Instance> instances = entry.getValue();
                for (Instance inst : instances) {
                    // 修改标签为实际故障类型（1,2,3）
                    inst.setClassValue(faultType);
                }
                keepDelayInstances.put(sid, instances);
            }
        }
    }

    public InspectionData inspect(Instances testData,
                                  LearningPerformanceEvaluator globalEvaluator,
                                  LearningPerformanceEvaluator localEvaluator, 
                                  AbstractClassifier scheme,
                                  Boolean blDelay, int validationWindow) {
        InspectionData result = new InspectionData();
        // 1. 获取 sid 属性
        Attribute sidAttr = testData.attribute("sid");
        List<String> sidValues = sidAttr.getAttributeValues();
        int idxSid = testData.indexOf(sidAttr);
    
        // 2. 获取 timestamp 属性（后续删除）
        Attribute tsAttr = testData.attribute("timestamp");
        int idxTs = testData.indexOf(tsAttr);
    
        // 3. 记录每个 sid 的故障类型（用于回溯）
        Map<String, Double> failedSidToType = new HashMap<>();
        List<String> recordSid = new ArrayList<>();
    
        for (int i = 0; i < testData.numInstances(); i++) {
            Instance inst = testData.instance(i);
            String sid = sidValues.get((int) inst.value(idxSid));
            recordSid.add(sid);
            double label = inst.classValue();
            if (label != 0) {   // 故障类型 1,2,3
                failedSidToType.put(sid, label);
            }
        }
    
        // 4. 删除 sid 和 timestamp 属性（模型不需要）
        testData.deleteAttributeAt(Math.max(idxSid, idxTs));
        testData.deleteAttributeAt(Math.min(idxSid, idxTs));
    
        // 5. 回溯修改缓存实例的标签
        if (blDelay) {
            backtracking(failedSidToType);   // 新版本 backtracking
        }
    
        // 6. 逐实例预测 & 缓存/评估
        for (int i = 0; i < testData.numInstances(); i++) {
            Instance inst = testData.instance(i);
            inst.setSerialNumber(recordSid.get(i));   // 复用 serialNumber 字段存储 sid
            double[] votes = scheme.getVotesForInstance(inst);
            if (blDelay) {
                inst.keepPredictedVotes(votes);
                keep(inst, validationWindow);
            } else {
                globalEvaluator.addResult(new InstanceExample(inst), votes);
                localEvaluator.addResult(new InstanceExample(inst), votes);
            }
        }
        return result;
    }

    public void updateModel(Instances trainingData, AbstractClassifier scheme, double downSampleRatio) {
        // 1. 获取 sid 和 timestamp 索引
        Attribute sidAttr = trainingData.attribute("sid");
        int idxSid = trainingData.indexOf(sidAttr);
        Attribute tsAttr = trainingData.attribute("timestamp");
        int idxTs = trainingData.indexOf(tsAttr);

        // 2. 统计正负样本（故障类=1,2,3 视为正样本）
        int cntNeg = 0, cntPos = 0;
        List<String> recordSid = new ArrayList<>();
        for (int i = 0; i < trainingData.numInstances(); i++) {
            Instance inst = trainingData.instance(i);
            double label = inst.classValue();
            if (label == 0) cntNeg++;
            else cntPos++;
            recordSid.add(sidAttr.getAttributeValues().get((int) inst.value(idxSid)));
        }

        // 3. 删除 sid 和 timestamp
        trainingData.deleteAttributeAt(Math.max(idxSid, idxTs));
        trainingData.deleteAttributeAt(Math.min(idxSid, idxTs));

        // 4. 计算不平衡比率
        double imbalanceRatio = (cntPos == 0) ? 1000.0 : (double) cntNeg / cntPos;
        scheme.updateDownSampleRatio(downSampleRatio * imbalanceRatio);

        // 5. 训练（带下采样/过采样）
        Random samplingRandom = new Random(randomSeed);
        for (int i = 0; i < trainingData.numInstances(); i++) {
            Instance inst = trainingData.instance(i);
            inst.setSerialNumber(recordSid.get(i));
            switch (learnerOption.getChosenIndex()) {
                case ENSEMBLE:
                case SINGLE_TREE:
                    scheme.trainOnInstance(inst);
                    break;
                case SINGLE_TREE_DOWN_SAMPLING:
                    int k;
                    if (inst.classValue() == 0) {
                        k = MiscUtils.poisson(1.0 / scheme.getDownSampleRatio(), samplingRandom);
                    } else {
                        k = MiscUtils.poisson(lambdaOption.getValue(), samplingRandom);
                    }
                    if (k > 0) {
                        Instance weightedInst = (Instance) inst.copy();
                        weightedInst.setWeight(inst.weight() * k);
                        scheme.trainOnInstance(weightedInst);
                    }
                    break;
            }
        }
    }
}
