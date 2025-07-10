#include <iostream>
#include <vector>
#include <fstream>
#include <memory>
#include <cassert>
#include <chrono>
#include <NvInfer.h>
#include <cuda_runtime.h>

#include "trt_c_api.h"

using namespace nvinfer1;

#define checkCuda(res) { checkCudaInline(res, __FILE__, __LINE__, false); }
#define assertCuda(res) { checkCudaInline(res, __FILE__, __LINE__, true); }

inline cudaError_t checkCudaInline(cudaError_t result, const char* file, int line, bool abort=false)
{
  if (result != cudaSuccess) {
    fprintf(stderr, "CUDA Runtime Error: %s:%d: %s\n", file, line, cudaGetErrorString(result));
    if (abort) {
      assert(result == cudaSuccess);
    }
  }
  return result;
}


class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << "[TensorRT] " << msg << std::endl;
    }
} gLogger;


// Load serialized engine into memory
std::vector<char> readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Unable to open file: " + path);
    size_t size = file.tellg();
    file.seekg(0);
    std::vector<char> buffer(size);
    file.read(buffer.data(), size);
    return buffer;
}


TrtContext::TrtContext(
    const std::string& enginePath, int maxBatchSize, int width, int height, 
    const char* inputName, const char* outputName
) 
:maxBatchSize(maxBatchSize), width(width), height(height),
inputName(inputName), outputName(outputName) {
    std::vector<char> engineData = readFile(enginePath);
    runtime = createInferRuntime(gLogger);
    
    engine = runtime -> deserializeCudaEngine(engineData.data(), engineData.size());
    if (!engine) { throw std::runtime_error("Failed to deserialize TensorRT engine"); }
    
    context = engine -> createExecutionContext();
    if (!context) { throw std::runtime_error("Failed to create TensorRT execution context"); }
    
    assertCuda( cudaStreamCreate(&stream) );
    
    assertCuda( cudaMalloc(&inputGPU, maxBatchSize * width * height * sizeof(float)) ); 
    assertCuda( cudaMalloc(&outputGPU, maxBatchSize * width * height * sizeof(float)) );
    
    assert( this -> context -> setInputTensorAddress(inputName, this -> inputGPU) );
    assert( this -> context -> setOutputTensorAddress(outputName, this -> outputGPU) );
}

TrtContext::~TrtContext() {
    cudaDeviceSynchronize();
    if (context) delete context;
    if (engine) delete engine;
    if (runtime) delete runtime;
    if (stream) cudaStreamDestroy(stream);
    if (inputGPU) cudaFree(inputGPU);
    if (outputGPU) cudaFree(outputGPU);
}


TrtContext* create_trt_context(
    const std::string& enginePath, int maxBatchSize, int width, int height, 
    const char* inputName, const char* outputName
) {
    return new TrtContext(enginePath, maxBatchSize, width, height, inputName, outputName);
}


void delete_trt_context(TrtContext *ctx) {
    if (ctx) {
        delete ctx;
    }
}


float run_inference(TrtContext *ctx, float *inputHost, float *outputHost, int batchSize) {
    assert(batchSize <= ctx->maxBatchSize && "Batch size exceeds maximum allowed size");

    int input_bytes = batchSize * ctx->width * ctx->height * sizeof(float);
    // Copy input to device
    assertCuda( cudaMemcpyAsync(ctx->inputGPU, inputHost, input_bytes, cudaMemcpyHostToDevice, ctx->stream) );
    
    auto input_dims = Dims3{batchSize, ctx->width, ctx->height};
    assert( ctx->context->setInputShape(ctx->inputName.c_str(), input_dims) );

    // Run inference (new API)
    ctx->context->enqueueV3(ctx->stream);  

    // Copy output back
    assertCuda( cudaMemcpyAsync(outputHost, ctx->outputGPU, input_bytes, cudaMemcpyDeviceToHost, ctx->stream));
    
    // Wait for inference to complete
    assertCuda( cudaStreamSynchronize(ctx->stream) );
    
    return outputHost[0];  // Return first output value for demonstration
}

int main() {
    const std::string enginePath = "model.plan";

    const int BATCH = 4;
    TrtContext *trtContext = new TrtContext(enginePath);
    
    float *inputHost, *outputHost;
    int sample_elements = BATCH * trtContext->width * trtContext->height;
    // int sample_bytes = sample_elements * sizeof(float);
    // cudaMallocHost(&inputHost, sample_bytes);
    // cudaMallocHost(&outputHost, sample_bytes);
    inputHost = new float[sample_elements];
    outputHost = new float[sample_elements];

    // Initialize inputHost to 1s
    for(int i=0; i<sample_elements; i++)
        inputHost[i] = 1.0f;
    
    
    // Run several iterations of inference
    int iterations=500;
    auto ts = std::chrono::high_resolution_clock::now();
    
    float res;
    for(int i=0; i<iterations; i++) {
        // Copy input to device TODO change to Async
        inputHost[0] = i;  // Change input for each iteration to see different outputs
        res = run_inference(trtContext, inputHost, outputHost, BATCH);
    }
    
    long long ela = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - ts
    ).count();

    std::cout << "First output float: " << res << std::endl;
    std::cout << "Time taken for " << iterations << " iterations: " << ela/1000 << " ms" << std::endl;
    std::cout << "Iters/second: " << (iterations * 1000000.0 / ela) << std::endl;
    std::cout << "Samples/second: " << BATCH * (iterations * 1000000.0 / ela) << std::endl;

    delete trtContext;

    return 0;
}
