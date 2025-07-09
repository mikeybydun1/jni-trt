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

TRTRun.class generated/TRTRun.h: TRTRun.java
	$(JAVAC) TRTRun.java -h generated/

TRTRun.o: TRTRun.cpp generated/TRTRun.h
	$(CXX) $(CXXFLAGS) -c TRTRun.cpp

Main.class: Main.java TRTRun.class
	$(JAVAC) Main.java
	
libTRTRun.so: TRTRun.o trt_c_api.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ TRTRun.o trt_c_api.o -L /usr/local/cuda/lib64 -lcudart_static
# $(CXX) $(CXXFLAGS) -o Main Main.cpp TRTTun.o -L$(JAVA_HOME)/lib -ljvm

clean:
	rm -f *.class
	rm -f generated/*.h
	rm -f generated/*.class
	rm -f *.o *.so
.PHONY: clean