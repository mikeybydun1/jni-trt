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

    std::string input2d_name;
    std::string input3d_name;
    std::string output_name;

    int width, height;
    int intput3d_max_batch_size;
    int output_dim3_size;

    float *input2d_GPU = nullptr; 
    float *input3d_GPU = nullptr; 
    float *output_GPU = nullptr;
    

    TrtContext(
        const std::string& engine_path, 
        const char* input2d_name="input2d", const char* input3d_name="input3d",
        const char* output_name="output",
        int width=400, int height=400, int intput3d_max_batch_size=32, int output_dim3_size=12
    );

    ~TrtContext();
};

TrtContext* create_trt_context(
        const std::string& engine_path, 
        const char* input2d_name="input2d", const char* input3d_name="input3d",
        const char* output_name="output",
        int width=400, int height=400, int intput3d_max_batch_size=32, int output_dim3_size=12
);

void delete_trt_context(TrtContext *ctx);

float run_inference(TrtContext *ctx, float *input2d_host, float* input3d_host, 
    float *output_host, int input3d_batch_size
);
#endif // TRT_C_API_H