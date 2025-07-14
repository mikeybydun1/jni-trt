JAVAC = javac
JAVA_HOME = /usr/lib/jvm/java-21-openjdk-amd64
CXX = g++
CXXFLAGS = -I$(JAVA_HOME)/include -I$(JAVA_HOME)/include/linux
CXXFLAGS += -I/usr/local/cuda/include
CXXFLAGS += -Wall
CXXFLAGS += -fPIC
LDFLAGS =  -L/usr/local/cuda/lib64 -lcudart_static -lnvinfer

all: Main.class libTRTRun.so trt_c_api.o trt_c_api

trt_c_api.o: trt_c_api.cpp trt_c_api.h
	$(CXX) $(CXXFLAGS) -c trt_c_api.cpp

trt_c_api: trt_c_api.o
	$(CXX) $(CXXFLAGS) -o $@ trt_c_api.o  $(LDFLAGS)

TRTRun.class generated/org_jtensorrt_TRTRun.h: org/jtensorrt/TRTRun.java
	$(JAVAC) org/jtensorrt/TRTRun.java -h generated/

TRTRun.o: TRTRun.cpp generated/org_jtensorrt_TRTRun.h
	$(CXX) $(CXXFLAGS) -c TRTRun.cpp

Main.class: org/jtensorrt/Main.java TRTRun.class
	$(JAVAC) org/jtensorrt/Main.java
	
libTRTRun.so: TRTRun.o trt_c_api.o
	$(CXX) $(CXXFLAGS) -o $@ TRTRun.o trt_c_api.o $(LDFLAGS) -shared

clean:
	find . -name "*.class" -delete
	rm -f generated/*
	rm -f *.o *.so
	rm -f trt_c_api
	echo $(objects)
.PHONY: clean

install: