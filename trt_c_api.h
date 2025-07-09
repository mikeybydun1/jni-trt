#ifndef TRT_C_API_H
#define TRT_C_API_H

#include <iostream>
#include <vector>
#include <fstream>
#include <memory>
#include <cassert>
#include <chrono>
#include <NvInferRuntime.h>
#include <NvInfer.h>
#include <cuda_runtime.h>


struct TrtContext {
    nvinfer1::IRuntime *runtime = nullptr;
    nvinfer1::ICudaEngine *engine = nullptr;
    nvinfer1::IExecutionContext *context = nullptr;
    cudaStream_t stream = nullptr;

    int maxBatchSize;
    int width, height;
    float *inputGPU = nullptr; 
    float *outputGPU = nullptr;
    std::string inputName;
    std::string outputName;

    TrtContext(
        const std::string& enginePath, int maxBatchSize=32, int width=400, int height=400, 
        const char* inputName="x", const char* outputName="output"
    );

    ~TrtContext();
};

TrtContext* create_trt_context(
    const std::string& enginePath, int maxBatchSize=32, int width=400, int height=400, 
    const char* inputName="x", const char* outputName="output"
) {
    return new TrtContext(enginePath, maxBatchSize, width, height, inputName, outputName);
}

void delete_trt_context(TrtContext *ctx) {
    if (ctx) {
        delete ctx;
    }
}

float run_inference(TrtContext *ctx, float *inputHost, float *outputHost, int batchSize);
#endif // TRT_C_API_H