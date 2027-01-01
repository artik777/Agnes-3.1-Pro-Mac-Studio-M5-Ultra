CXX := clang++
FLAGS := -std=c++20 -O3 -Wall -Wextra -fobjc-arc -framework Metal -framework Foundation
WEIGHTS ?= mlx-e8-n8-fp16-37995d60
PYTHON ?= python3
DEPTH ?= 4
.PHONY: all check check-stack unit bench bench-stack nax test-sparse
all: build/agnes_metal

build:
	mkdir -p $@

build/agnes_metal: src/main.mm src/metal.hpp src/layer.hpp src/ngram.hpp src/prefill.hpp src/batch.hpp src/dflash2.hpp | build
	$(CXX) $(FLAGS) $< -o $@

build/nax: bench/nax.mm src/metal.hpp | build
	$(CXX) $(FLAGS) $< -o $@

build/test_sparse: tests/test_sparse.mm src/metal.hpp | build
	$(CXX) $(FLAGS) $< -o $@

test-sparse: build/test_sparse
	./build/test_sparse $(WEIGHTS)

nax: build/nax
	./build/nax $(WEIGHTS)

check: all
	$(PYTHON) tests/compare.py $(WEIGHTS)

unit:
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py'

check-stack: all
	$(PYTHON) tests/stack.py $(WEIGHTS) --depth $(DEPTH)
	$(PYTHON) tests/export.py $(WEIGHTS) --check-reset $(DEPTH)

bench-stack: all
	./build/agnes_metal $(WEIGHTS) speed $(DEPTH) 248044 42 100 101

bench: all
	./build/agnes_metal $(WEIGHTS) bench 248044 42 100 101
