JAVAC = javac
JAVA_HOME = /usr/lib/jvm/java-21-openjdk-amd64
CXX = g++
CXXFLAGS = -I$(JAVA_HOME)/include -I$(JAVA_HOME)/include/linux
# CXXFLAGS += -std=c++11
# CXXFLAGS += -g -O0
CXXFLAGS += -Wall
CXXFLAGS += -fPIC -shared
LDFLAGS = -shared
# -L$(JAVA_HOME)/lib -ljvm
all: Main.class libTRTRun.so

TRTRun.class generated/TRTRun.h: TRTRun.java
	$(JAVAC) TRTRun.java -h generated/

TRTRun.o: TRTRun.cpp generated/TRTRun.h
	$(CXX) $(CXXFLAGS) -c TRTRun.cpp

Main.class: Main.java TRTRun.class
	$(JAVAC) Main.java	
	
libTRTRun.so: TRTRun.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ TRTRun.o
# $(CXX) $(CXXFLAGS) -o Main Main.cpp TRTTun.o -L$(JAVA_HOME)/lib -ljvm

clean:
	rm -f *.class
	rm -f generated/*.h
	rm -f generated/*.class
	rm -f *.o *.so
.PHONY: clean