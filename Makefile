SUBDIRS = nvidia_maxwell_bypass nvidia_kepler_k80 intel_xeon_phi_mmio

all:
	@for d in $(SUBDIRS); do $(MAKE) -C $$d all || exit 1; done

test:
	@for d in $(SUBDIRS); do $(MAKE) -C $$d clean test || exit 1; done

clean:
	@for d in $(SUBDIRS); do $(MAKE) -C $$d clean || exit 1; done
