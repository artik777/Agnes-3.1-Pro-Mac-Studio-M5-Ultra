CXX := clang++
FLAGS := -std=c++20 -O3 -Wall -Wextra -fobjc-arc -framework Metal -framework Foundation
WEIGHTS ?= mlx-e6-n8-37995d60
PYTHON ?= python3
.PHONY: all check bench
all: build/agnes_metal

build:
	mkdir -p $@

build/agnes_metal: src/main.mm src/metal.hpp src/layer.hpp | build
	$(CXX) $(FLAGS) $< -o $@

check: all
	$(PYTHON) tests/compare.py $(WEIGHTS)

bench: all
	./build/agnes_metal $(WEIGHTS) bench 248044 42 100 101
