#include <iostream>
#include <string>
#include "generated/org_jtensorrt_TRTRun.h"
#include "trt_c_api.h"


JNIEXPORT jlong JNICALL Java_org_jtensorrt_TRTRun_loadModelPlanNative(
    JNIEnv *env, jclass cls, jstring fname, jint input3d_max_batch_size, jint output_dim3_size
) {
    const char *c_modelPath = env->GetStringUTFChars(fname, nullptr);
    std::string modelPath(c_modelPath);
    env->ReleaseStringUTFChars(fname, c_modelPath);

    // Load the TensorRT model plan from the specified file
    std::cout << "Loading model plan from: " << modelPath << std::endl;
    TrtContext *ctx = create_trt_context(
        modelPath, 
        "input2d", "input3d",
        "output",
        400, 400,
        input3d_max_batch_size, // max input3d batch size
        output_dim3_size  // output dim3 size
    );

    std::cout << "TRTTun.cpp: loadModelPlan: &ctx: " << std::hex << ctx << std::endl;
    assert(ctx != nullptr && "Failed to create TrtContext");
    
    // Return pointer to the new TrtContext reprsented as java long (64bit) type
    jlong java_long_trtctx_ptr = static_cast<jlong>( reinterpret_cast<intptr_t>(ctx) );
    std::cout << "Model plan loaded successfully." << std::endl << std::endl;
    return java_long_trtctx_ptr;
}

JNIEXPORT void JNICALL Java_org_jtensorrt_TRTRun_freeModelPlanNative(JNIEnv *env, jclass cls, jlong nativeTrtContext) {
    std::cout << "Freeing model plan" << std::endl;
    
    // Retrieve the TrtContext pointer from the Java object
    TrtContext *ctx = reinterpret_cast<TrtContext*>(static_cast<intptr_t>(nativeTrtContext));
    assert(ctx != nullptr && "TrtContext is null");
    std::cout << "TRTTun.cpp: freeModelPlan: &ctx: " << std::hex << ctx << std::endl;
    
    // Delete the TrtContext to free resources
    delete_trt_context(ctx);
    std::cout << "Model plan freed successfully." << std::endl << std::endl;
  }


JNIEXPORT jfloatArray JNICALL Java_org_jtensorrt_TRTRun_runModelNative(
    JNIEnv *env, jclass cls, jlong nativeTrtContext,
    jfloatArray jinput2d, jfloatArray jinput3d, jint jinput3d_batch_size
) {
    // Retrieve the TrtContext pointer from the Java object
    TrtContext *ctx = reinterpret_cast<TrtContext*>(static_cast<intptr_t>(nativeTrtContext));
    assert(ctx != nullptr && "TrtContext is null");

    // Get the input arrays from Java
    float *input2d_host = env->GetFloatArrayElements(jinput2d, nullptr);
    float *input3d_host = env->GetFloatArrayElements(jinput3d, nullptr);
    int input2d_length = env->GetArrayLength(jinput2d);
    int input3d_length = env->GetArrayLength(jinput3d);

    // Validate inputs
    assert(input2d_length == ctx->width * ctx->height && "Input2D array size mismatch");
    assert(input3d_length == jinput3d_batch_size * ctx->width * ctx->height
        && "Input3D array size mismatch");
    assert(input2d_host != nullptr && "Failed to get input2d array elements");
    assert(input3d_host != nullptr && "Failed to get input3d array elements");

    // Prepare output array
    int output_elements = ctx->width * ctx->height * ctx->output_dim3_size;
    jfloatArray joutput = env->NewFloatArray(output_elements);
    assert(joutput != nullptr && "Failed to create output array");

    jfloat *output_host = env->GetFloatArrayElements(joutput, nullptr);
    assert(output_host != nullptr && "Failed to get output array elements");

    // Run inference
    run_inference(ctx, input2d_host, input3d_host, output_host, jinput3d_batch_size);

    // Release handle on float arrays to allow garbage collection
    env->ReleaseFloatArrayElements(jinput2d, input2d_host, 0);
    env->ReleaseFloatArrayElements(jinput3d, input3d_host, 0);
    env->ReleaseFloatArrayElements(joutput, output_host, 0);

    // std::cout << "Inference completed. Result: " << output_host[0] << std::endl;
    return joutput;
}