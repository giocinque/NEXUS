include ../common.mk

# NEXUS: our own GPU simulator (built alongside simx, does not replace it yet)

DESTDIR ?= $(CURDIR)
SRC_DIR := $(VORTEX_HOME)/sim/NEXUS

CXXFLAGS += -std=c++17 -Wall -Wextra -O2

PROJECT := nexus
SRCS := $(SRC_DIR)/nexus.cpp $(SRC_DIR)/reg_file.cpp

all: $(DESTDIR)/$(PROJECT)

$(DESTDIR)/$(PROJECT): $(SRCS)
	$(CXX) $(CXXFLAGS) $^ -o $@

run: $(DESTDIR)/$(PROJECT)
	$(DESTDIR)/$(PROJECT)

clean:
	rm -f $(DESTDIR)/$(PROJECT)

.PHONY: all run clean
