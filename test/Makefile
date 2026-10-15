# Makefile for the C++ DMRG benchmark.
# Mirrors the layout of ITensor's tutorial/project_template/Makefile.
#
# The library lives outside this working folder; point LIBRARY_DIR at it.

LIBRARY_DIR=/Users/kvasaari/Documents/Julia/ITensor_libs/ITensor

APP=heisenberg_dmrg
CCFILES=$(APP).cc

include $(LIBRARY_DIR)/this_dir.mk
include $(LIBRARY_DIR)/options.mk

$(APP): $(CCFILES) $(ITENSOR_LIBS)
	$(CCCOM) $(CCFLAGS) $(CCFILES) -o $(APP) $(LIBFLAGS)

.PHONY: clean
clean:
	rm -f $(APP)
