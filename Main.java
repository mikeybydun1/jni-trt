public class Main {
    static {
        // System.loadLibrary("nvinfer");
        System.loadLibrary("TRTRun");
    }

    public static void main(String[] args)  throws Exception {
        TRTRun trtRun = new TRTRun();
        trtRun.loadModelPlan("model.plan");
        float result = trtRun.runModel();
        System.out.println("Model output: " + result); 
        trtRun = null;
        System.gc();  // TODO remove and verify that freeModelPlan is called
    }
}