public class TRTRun {
    private long nativeTrtContext;

    public native void loadModelPlan(String fname);  // TODO make private; call from constructor
    public native void freeModelPlan();  // TODO make private; call from destructor
    public native float runModel();

    @Override
    protected void finalize() throws Throwable {
        if (nativeTrtContext != 0) {
            freeModelPlan();
        }
        super.finalize();
    }
}
