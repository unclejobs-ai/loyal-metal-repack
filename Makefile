CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra

all: repack_tq1

repack_tq1: repack_tq1.cpp
	$(CXX) $(CXXFLAGS) repack_tq1.cpp -o repack_tq1

test: repack_tq1
	./repack_tq1 --self-test

clean:
	rm -f repack_tq1

.PHONY: all test clean
