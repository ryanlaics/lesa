# ACORN native baseline

Included: the repaired ACORN.cpp implementation, one-element allocation patch,
C++ bridge and Python query adapter. Query/build parameters remain in the adapter:
gamma is supplied by the caller (paper: 12), M=32, M_beta=64; query ef=128.

Build against https://github.com/stanford-futuredata/ACORN (the ACORN fork of Faiss), with OpenMP and BLAS, not standard Faiss.
The original local source snapshot had no Git revision metadata; the bundled
ACORN_fixed.cpp and its checksum identify the repaired file.
Replace faiss/impl/ACORN.cpp with ACORN_fixed.cpp (or apply fix.patch), build that
library, then compile bridge.cpp as a shared library linked to it. Keep the
upstream license with the external source tree. No native binaries are bundled.

Set LESA_ACORN_LIBRARY to the resulting bridge library. On macOS, set
LESA_OPENMP_LIBRARY if explicit loading of libomp is needed. Set
LESA_ACORN_WORKER_PID to the current process ID inside a dedicated worker before
constructing CorrectedACORN. The loader paths are the only adapter changes.
Saved indexes, vectors and coordinates are supplied externally.
