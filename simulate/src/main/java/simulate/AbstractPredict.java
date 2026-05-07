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
        public int index = -1;
        public double[] votes = new double[0];
        public Measurement[] globalMeasurements = new Measurement[0];
        public Measurement[] localMeasurements = new Measurement[0];
        public Measurement[] modelMeasurements = new Measurement[0];

        @Override
        public String toString() {
            StringBuilder result = new StringBuilder();
            result.append("Index " + index + "\n");
            result.append("Votes\n");
            for (int i = 0; i < votes.length; i++)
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
        StringBuilder builder;
        double temp;
        int dotPosition;
        int currentPos;
        long precisionValue;
        char separator;

        temp = value * Math.pow(10.0, afterDecimalPoint);
        if (Math.abs(temp) < Long.MAX_VALUE) {
            precisionValue = (temp > 0) ? (long)(temp + 0.5) : -(long)(Math.abs(temp) + 0.5);
            if (precisionValue == 0)
                builder = new StringBuilder(String.valueOf(0));
            else
                builder = new StringBuilder(String.valueOf(precisionValue));

            if (afterDecimalPoint == 0)
                return builder.toString();

            separator = '.';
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
    protected static final String SOURCE_DOMAIN = "source";
    protected static final String TARGET_DOMAIN = "target";
    protected static final String TEST = "test";
    protected static final String TRAIN = "train";
    protected static final String TEST_TRAIN = "test and train";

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

    public FloatOption lambdaOption = new FloatOption("lambda", 'b', "lambda for oversampling positive class in single tree", 6);
    
    protected static final int NUM_CLASSES = 4;
    protected static final int WARMUP_WINDOWS = 12;
    protected static final int PREDICTION_HORIZON = 12;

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
        Instances result = null;
        try {
            File tmp = new File(filename);
            FileInputStream fileStream = new FileInputStream(tmp.getAbsolutePath());
            Reader reader = new BufferedReader(new InputStreamReader(fileStream));
            Range range = new Range("-1");
            result = new Instances(reader, range);
            result.setClassIndex(classIndex);
            try {
                while (result.readInstance(null));
            } catch (Exception e) {
                System.err.println("Error reading instance from: " + filename);
            }
        } catch (Exception e) {
            System.err.println("Failed to load dataset: " + filename);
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
        
        if (testData == null) {
            return result;
        }
        
        Attribute sidAttr = testData.attribute("sid");
        Attribute tsAttr = testData.attribute("timestamp");
        
        if (sidAttr == null || tsAttr == null) {
            return result;
        }
        
        int idxSid = testData.indexOf(sidAttr);
        int idxTs = testData.indexOf(tsAttr);
        
        List<String> sidValues = null;
        if (sidAttr.isNominal()) {
            sidValues = sidAttr.getAttributeValues();
        }
        
        Map<String, Double> failedSidToType = new HashMap<>();
        List<String> recordSid = new ArrayList<>();
        
        for (int i = 0; i < testData.numInstances(); i++) {
            Instance inst = testData.instance(i);
            String sid;
            if (sidAttr.isNominal() && sidValues != null) {
                int sidIndex = (int) inst.value(idxSid);
                sid = sidIndex >= 0 && sidIndex < sidValues.size() ? sidValues.get(sidIndex) : "unknown";
            } else {
                sid = String.valueOf((int) inst.value(idxSid));
            }
            recordSid.add(sid);
            double label = inst.classValue();
            if (label != 0) {
                failedSidToType.put(sid, label);
            }
        }
        
        int maxIdx = Math.max(idxSid, idxTs);
        int minIdx = Math.min(idxSid, idxTs);
        testData.deleteAttributeAt(maxIdx);
        testData.deleteAttributeAt(minIdx);
        
        if (blDelay && !failedSidToType.isEmpty()) {
            backtracking(failedSidToType);
        }
        
        for (int i = 0; i < testData.numInstances(); i++) {
            Instance inst = testData.instance(i);
            inst.setSerialNumber(recordSid.get(i));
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
        Attribute sidAttr = trainingData.attribute("sid");
        int idxSid = trainingData.indexOf(sidAttr);
        Attribute tsAttr = trainingData.attribute("timestamp");
        int idxTs = trainingData.indexOf(tsAttr);
        
        int cntNeg = 0, cntPos = 0;
        List<String> recordSid = new ArrayList<>();
        
        List<String> sidValues = null;
        if (sidAttr.isNominal()) {
            sidValues = sidAttr.getAttributeValues();
        }
        
        for (int i = 0; i < trainingData.numInstances(); i++) {
            Instance inst = trainingData.instance(i);
            double label = inst.classValue();
            if (label == 0) cntNeg++;
            else cntPos++;
            
            String sid;
            if (sidAttr.isNominal() && sidValues != null) {
                int sidIndex = (int) inst.value(idxSid);
                sid = sidIndex >= 0 && sidIndex < sidValues.size() ? sidValues.get(sidIndex) : "unknown";
            } else {
                sid = String.valueOf((int) inst.value(idxSid));
            }
            recordSid.add(sid);
        }
        
        int maxIdx = Math.max(idxSid, idxTs);
        int minIdx = Math.min(idxSid, idxTs);
        trainingData.deleteAttributeAt(maxIdx);
        trainingData.deleteAttributeAt(minIdx);
        
        double imbalanceRatio = (cntPos == 0) ? 1000.0 : (double) cntNeg / cntPos;
        scheme.updateDownSampleRatio(downSampleRatio * imbalanceRatio);
        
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
