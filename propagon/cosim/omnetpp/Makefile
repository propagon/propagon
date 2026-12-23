# Copyright (c) 2026 JuliaSpace LLC
# SPDX-License-Identifier: MIT
#
# Builds the library src/libpropagon for simulations with INET. First run the
# setenv scripts of OMNeT++ and INET, then:  make      (or: make MODE=debug)

.PHONY: all clean

all: src/Makefile
	$(MAKE) -C src

src/Makefile:
	@test -n "$(INET_ROOT)" || { echo "INET_ROOT is not set: run '. setenv' in the folder of INET"; exit 1; }
	cd src && opp_makemake -f --deep --make-so -o propagon -O ../out -KINET_PROJ="$(INET_ROOT)" -DINET_IMPORT \
	    '-I$$(INET_PROJ)/src' '-L$$(INET_PROJ)/src' '-lINET$$(D)'

clean:
	rm -rf out src/Makefile src/libpropagon*
