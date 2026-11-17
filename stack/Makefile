# Stack engine (CPU) build: g++ -O3 -std=c++17 against the vendored champion header.
plp_stack: plp_stack.cpp plp_common_champion.hpp
	g++ -O3 -std=c++17 plp_stack.cpp -o plp_stack

.PHONY: clean
clean:
	rm -f plp_stack
