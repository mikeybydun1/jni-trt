public class TRTRun {
    private long nativeTrtContext;

    private static native long loadModelPlanNative(String fname);
    private static native float[] runModelNative(
        long trt_context, float[] input2d, float[] input3d, int input3d_batch_size
    );
    private static native void freeModelPlanNative(long trt_context);

    public TRTRun(String fname) {
        nativeTrtContext = loadModelPlanNative(fname);
    }

    public float[] runModel(float[] input2d, float[] input3d, int input3d_batch_size) {
        return runModelNative(nativeTrtContext, input2d, input3d, input3d_batch_size);
    }

    @Override
    protected void finalize() throws Throwable {
        if (nativeTrtContext != 0) {
            freeModelPlanNative(nativeTrtContext);
        }
        super.finalize();
    }
}
