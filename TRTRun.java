public class TRTRun {
    private long nativeTrtContext;

    private static native long loadModelPlanNative(String fname);
    private static native float runModelNative(long trt_context);
    private static native void freeModelPlanNative(long trt_context);

    public TRTRun(String fname) {
        nativeTrtContext = loadModelPlanNative(fname);
    }

    public float runModel() {
        return runModelNative(nativeTrtContext);
    }

    @Override
    protected void finalize() throws Throwable {
        if (nativeTrtContext != 0) {
            freeModelPlanNative(nativeTrtContext);
        }
        super.finalize();
    }
}
