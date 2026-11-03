# Makefile for the C++ DMRG benchmark.
# Mirrors the layout of ITensor's tutorial/project_template/Makefile.
#
# The library lives outside this working folder. By default it is expected as a
# sibling of this project:
#
#     <parent>/ITensor_libs/ITensor          <-- LIBRARY_DIR
#     <parent>/ITensor_proj/test             <-- here
#
# so the location is derived from this Makefile's own path and survives moving
# or renaming <parent>. Override it for a different layout:
#
#     make LIBRARY_DIR=/path/to/ITensor

LIBRARY_DIR ?= $(abspath $(CURDIR)/../../ITensor_libs/ITensor)

APP=heisenberg_dmrg
CCFILES=$(APP).cc

include $(LIBRARY_DIR)/this_dir.mk
include $(LIBRARY_DIR)/options.mk

# this_dir.mk records the absolute path the library was built with. Derive the
# prefix from LIBRARY_DIR instead, so a stale record cannot point the build at a
# directory that no longer exists after a rename. All of options.mk's path
# variables (PREFIX, ITENSOR_LIBDIR, ITENSOR_INCLUDEFLAGS, LIBFLAGS, ...) are
# recursively expanded, so overriding THIS_DIR here reaches all of them.
override THIS_DIR := $(LIBRARY_DIR)

$(APP): $(CCFILES) $(ITENSOR_LIBS)
	$(CCCOM) $(CCFLAGS) $(CCFILES) -o $(APP) $(LIBFLAGS)

.PHONY: clean
clean:
	rm -f $(APP)
