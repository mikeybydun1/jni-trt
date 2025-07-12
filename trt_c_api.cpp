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
        const std::string& engine_path, 
        const char* input2d_name, const char* input3d_name,
        const char* output_name,
        int width, int height, int intput3d_max_batch_size, int output_dim3_size
) 
:input2d_name(input2d_name), input3d_name(input3d_name), output_name(output_name),
width(width), height(height), 
intput3d_max_batch_size(intput3d_max_batch_size), output_dim3_size(output_dim3_size) {
    std::vector<char> engineData = readFile(engine_path);
    runtime = createInferRuntime(gLogger);
    
    engine = runtime -> deserializeCudaEngine(engineData.data(), engineData.size());
    if (!engine) { throw std::runtime_error("Failed to deserialize TensorRT engine"); }
    
    context = engine -> createExecutionContext();
    if (!context) { throw std::runtime_error("Failed to create TensorRT execution context"); }
    
    assertCuda( cudaStreamCreate(&stream) );
    
    assertCuda( cudaMalloc(&input2d_GPU, width * height * sizeof(float)) ); 
    assertCuda( cudaMalloc(&input3d_GPU, intput3d_max_batch_size * width * height * sizeof(float)) ); 
    assertCuda( cudaMalloc(&output_GPU, width * height * output_dim3_size * sizeof(float)) );
    
    assert( this -> context -> setInputTensorAddress(input2d_name, this -> input2d_GPU) );
    assert( this -> context -> setInputTensorAddress(input3d_name, this -> input3d_GPU) );
    assert( this -> context -> setOutputTensorAddress(output_name, this -> output_GPU) );
}

TrtContext::~TrtContext() {
    cudaDeviceSynchronize();
    if (context) delete context;
    if (engine) delete engine;
    if (runtime) delete runtime;
    if (stream) cudaStreamDestroy(stream);
    if (input2d_GPU) cudaFree(input2d_GPU);
    if (input3d_GPU) cudaFree(input3d_GPU);
    if (output_GPU) cudaFree(output_GPU);
}


TrtContext* create_trt_context(
    const std::string& engine_path, 
    const char* input2d_name, const char* input3d_name,
    const char* output_name,
    int width, int height, int intput3d_batch_size, int output_dim3_size
) {
    return new TrtContext(engine_path, input2d_name, input3d_name, output_name,
        width, height, intput3d_batch_size, output_dim3_size);
}


void delete_trt_context(TrtContext *ctx) {
    if (ctx) {
        delete ctx;
    }
}


void run_inference(
    TrtContext *ctx, float *input2d_host, float* input3d_host, 
    float *output_host, int input3d_batch_size
) {
    assert(input3d_batch_size <= ctx->intput3d_max_batch_size && "Batch size exceeds maximum allowed size");

    int input2d_bytes = ctx->width * ctx->height * sizeof(float);
    int input3d_bytes = input3d_batch_size * ctx->width * ctx->height * sizeof(float);
    int output_bytes = ctx->width * ctx->height * ctx->output_dim3_size * sizeof(float);

    // Copy inputs to device
    assertCuda( cudaMemcpyAsync(ctx->input2d_GPU, input2d_host, input2d_bytes, cudaMemcpyHostToDevice, ctx->stream) );
    assertCuda( cudaMemcpyAsync(ctx->input3d_GPU, input3d_host, input3d_bytes, cudaMemcpyHostToDevice, ctx->stream) );
    
    auto input2d_dims = Dims2{ctx->width, ctx->height};
    auto input3d_dims = Dims3{input3d_batch_size, ctx->width, ctx->height};

    assert( ctx->context->setInputShape(ctx->input2d_name.c_str(), input2d_dims) );
    assert( ctx->context->setInputShape(ctx->input3d_name.c_str(), input3d_dims) );

    // Run inference (new API)
    ctx->context->enqueueV3(ctx->stream);  

    // Copy output back
    assertCuda( cudaMemcpyAsync(output_host, ctx->output_GPU, output_bytes, cudaMemcpyDeviceToHost, ctx->stream));
    
    // Wait for inference to complete
    assertCuda( cudaStreamSynchronize(ctx->stream) );
}

int main() {
    const std::string enginePath = "model_2p.plan";

    const int BATCH = 4;
    TrtContext *trtContext = create_trt_context(
        enginePath,
        "input2d", "input3d",
        "output",
        400, 400,
        32, // max input3d batch size
        12  // output dim3 size
    );
    
    int input2d_elements = trtContext->width * trtContext->height;
    int input3d_elements = BATCH * trtContext->width * trtContext->height;
    int output_elements = trtContext->width * trtContext->height * trtContext->output_dim3_size;

    // float *input2d = new float[input2d_elements];
    // float *input3d = new float[input3d_elements];
    // float *output = new float[output_elements];

    float *input2d, *input3d, *output;
    assertCuda( cudaMallocHost(&input2d, input2d_elements * sizeof(float)) );
    assertCuda( cudaMallocHost(&input3d, input3d_elements * sizeof(float)) );
    assertCuda( cudaMallocHost(&output, output_elements * sizeof(float)) ); 

    // Initialize inputs to 1s
    for(int i=0; i<input2d_elements; i++)
        input2d[i] = 1.0f;

    for(int i=0; i<input3d_elements; i++)
        input3d[i] = 1.0f;
    
    // Run several iterations of inference
    int iterations=500;
    auto ts = std::chrono::high_resolution_clock::now();

    for(int i=0; i<iterations; i++) {
        // Copy input to device TODO change to Async
        input2d[0] = i;  // Change input for each iteration to see different outputs
        run_inference(trtContext, input2d, input3d, output, BATCH);
    }
    
    long long ela = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - ts
    ).count();

    std::cout << "First output float: " << output[0] << std::endl;
    std::cout << "Time taken for " << iterations << " iterations: " << ela/1000 << " ms" << std::endl;
    std::cout << "Iters/second: " << (iterations * 1000000.0 / ela) << std::endl;
    std::cout << "Samples/second: " << BATCH * (iterations * 1000000.0 / ela) << std::endl;

    delete trtContext;
    assertCuda( cudaFreeHost(input2d) );
    assertCuda( cudaFreeHost(input3d) );
    assertCuda( cudaFreeHost(output) );
    return 0;
}
