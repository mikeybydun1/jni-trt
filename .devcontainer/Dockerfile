# Use the official NVIDIA TensorRT base image with Python 3
FROM nvcr.io/nvidia/tensorrt:25.05-py3

# Install JDK
RUN apt-get update \
    && apt-get install -y \
        openjdk-21-jdk \
        gdb \
        file \
        maven \
    && apt clean \
    && rm -rf /var/lib/apt/lists/*

 # Set environment variables for Java
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"
