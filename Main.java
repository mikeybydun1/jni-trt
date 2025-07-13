public class Main {
    static {
        // System.loadLibrary("nvinfer");
        System.loadLibrary("TRTRun");
    }

    public static void main(String[] args)  throws Exception {
        TRTRun trtRun = new TRTRun("model_2p.plan", 32, 12);

        int input3d_batch_size = 4;
        float input3d[] = new float[input3d_batch_size * 400 * 400];
        float input2d[] = new float[400 * 400];

        for (int i = 0; i < input3d.length; i++) {
            // input3d[i] = (i+1) / 256.0f;
            input3d[i] = 1.0f;
        }
        for (int i = 0; i < input2d.length; i++) {
            // input2d[i] = (i+1) % 256 + 0.3f;
            input2d[i] = 1.0f;
        }

        // Run the model multiple times to test performance
        // measure time for 500 iterations
        int iterations = 500;
        float result[] = {};
        long ts = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            input2d[0] = i;
            result = trtRun.runModel(input2d, input3d, input3d_batch_size);
        }
        ts = System.nanoTime() - ts;

        System.out.println("Model output: " + result[0]);
        System.out.printf("Time taken for %d iterations: %.3f ms\n",  iterations, ts / 1000000.0);
        System.out.printf("Iters/second: %.3f\n", iterations * 1000000000.0 / ts);
        System.out.printf("Samples/second: %.3f\n",
            input3d_batch_size * (iterations * 1000000000.0 / ts)
        );
        trtRun = null;
        System.gc();  // TODO remove and verify that freeModelPlan is called
    }
}