#include <iostream>
#include <string>
#include "generated/TRTRun.h"
#include "trt_c_api.h"


static void setTrtContext(JNIEnv* env, jobject obj, TrtContext* ptr) {
    jclass cls = env->GetObjectClass(obj);
    jfieldID fid = env->GetFieldID(cls, "nativeTrtContext", "J");
    env->SetLongField(
        obj, fid, 
        static_cast<jlong>(
            reinterpret_cast<intptr_t>(ptr)
        )
    );
}


static TrtContext* getTrtContext(JNIEnv* env, jobject obj) {
    jclass cls = env->GetObjectClass(obj);
    jfieldID fid = env->GetFieldID(cls, "nativeTrtContext", "J");
    jlong ptrVal = env->GetLongField(obj, fid);
    return reinterpret_cast<TrtContext*>(
        static_cast<intptr_t>(ptrVal)
    );
}


JNIEXPORT void JNICALL Java_TRTRun_loadModelPlan(JNIEnv *env, jobject obj, jstring fname) {
    const char *c_modelPath = env->GetStringUTFChars(fname, nullptr);
    std::string modelPath(c_modelPath);
    env->ReleaseStringUTFChars(fname, c_modelPath);

    // Load the TensorRT model plan from the specified file
    std::cout << "Loading model plan from: " << modelPath << std::endl;
    TrtContext *ctx = create_trt_context(modelPath, 32, 400, 400, "x", "output");
    std::cout << "TRTTun.cpp: loadModelPlan: &ctx: " << std::hex << ctx << std::endl;
    assert(ctx != nullptr && "Failed to create TrtContext");
    
    // Set the TrtContext pointer in the Java object
    setTrtContext(env, obj, ctx);
    
    std::cout << "Model plan loaded successfully." << std::endl << std::endl;
}


JNIEXPORT void JNICALL Java_TRTRun_freeModelPlan
  (JNIEnv *env, jobject obj) {
    std::cout << "Freeing model plan" << std::endl;
    
    // Retrieve the TrtContext pointer from the Java object
    TrtContext *ctx = getTrtContext(env, obj);
    assert(ctx != nullptr && "TrtContext is null");
    std::cout << "TRTTun.cpp: freeModelPlan: &ctx: " << std::hex << ctx << std::endl;
    
    // Delete the TrtContext to free resources
    delete_trt_context(ctx);
    setTrtContext(env, obj, nullptr); // Clear the pointer in the Java object
    std::cout << "Model plan freed successfully." << std::endl << std::endl;
  }


JNIEXPORT jfloat JNICALL Java_TRTRun_runModel(JNIEnv *env, jobject obj) {
    std::cout << "runModel called" << std::endl;

    // Retrieve the TrtContext pointer from the Java object
    TrtContext *ctx = getTrtContext(env, obj);
    assert(ctx != nullptr && "TrtContext is null");
    std::cout << "TRTTun.cpp: runModel: &ctx: " << std::hex << ctx << std::endl;
    
    return 0.0f; 
}