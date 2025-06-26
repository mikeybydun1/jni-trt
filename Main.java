public class Main {
    static {
        System.loadLibrary("TRTRun");
    }

    public static void main(String[] args) {
        TRTRun trtRun = new TRTRun();
        trtRun.loadModelPlan("model.plan");
        float result = trtRun.runModel();
        System.out.println("Model output: " + result); 
    }
}