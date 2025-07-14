JAVAC = javac
JAVA_HOME = /usr/lib/jvm/java-21-openjdk-amd64
CXX = g++
CXXFLAGS = -I$(JAVA_HOME)/include -I$(JAVA_HOME)/include/linux
CXXFLAGS += -I/usr/local/cuda/include
# CXXFLAGS += -I/usr/include/x86_64-linux-gnu
# CXXFLAGS += -std=c++11
# CXXFLAGS += -g -O0
CXXFLAGS += -Wall
CXXFLAGS += -fPIC
LDFLAGS = -shared
# -L$(JAVA_HOME)/lib -ljvm
all: Main.class libTRTRun.so trt_c_api.o trt_c_api

trt_c_api.o: trt_c_api.cpp trt_c_api.h
	$(CXX) $(CXXFLAGS) -c trt_c_api.cpp

trt_c_api: trt_c_api.o
	$(CXX) $(CXXFLAGS) -o $@ trt_c_api.o -L /usr/local/cuda/lib64 -lcudart_static -lnvinfer

TRTRun.class generated/org_jtensorrt_TRTRun.h: org/jtensorrt/TRTRun.java
	$(JAVAC) org/jtensorrt/TRTRun.java -h generated/

TRTRun.o: TRTRun.cpp generated/org_jtensorrt_TRTRun.h
	$(CXX) $(CXXFLAGS) -c TRTRun.cpp

Main.class: org/jtensorrt/Main.java TRTRun.class
	$(JAVAC) org/jtensorrt/Main.java
	
libTRTRun.so: TRTRun.o trt_c_api.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ TRTRun.o trt_c_api.o -L /usr/local/cuda/lib64 -lcudart_static -lnvinfer

clean:
	find . -name "*.class" -delete
	rm -f generated/*
	rm -f *.o *.so
	rm -f trt_c_api
	echo $(objects)
.PHONY: clean