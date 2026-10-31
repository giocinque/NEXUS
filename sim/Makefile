ROOT_DIR := $(realpath ..)
include $(ROOT_DIR)/config.mk

all: simx nexus rtlsim opaesim xrtsim

simx:
	$(MAKE) -C simx

nexus:
	$(MAKE) -C NEXUS

rtlsim:
	$(MAKE) -C rtlsim

opaesim:
	$(MAKE) -C opaesim

xrtsim:
	$(MAKE) -C xrtsim

clean:
	$(MAKE) -C simx clean
	$(MAKE) -C NEXUS clean
	$(MAKE) -C rtlsim clean
	$(MAKE) -C opaesim clean
	$(MAKE) -C xrtsim clean

.PHONY: all simx nexus rtlsim opaesim xrtsim clean