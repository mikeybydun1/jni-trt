public class TRTRun {
    static {
        // System.loadLibrary("nvinfer");
        System.loadLibrary("TRTRun");
    }
    private long nativeTrtContext;

    private static native long loadModelPlanNative(
        String fname, int input3d_max_batch_size, int output_dim3
    );
    private static native float[] runModelNative(
        long trt_context, float[] input2d, float[] input3d, int input3d_batch_size
    );
    private static native void freeModelPlanNative(long trt_context);

    public TRTRun(String fname, int input3d_max_batch_size, int output_dim3) {
        nativeTrtContext = loadModelPlanNative(fname, input3d_max_batch_size, output_dim3);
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
