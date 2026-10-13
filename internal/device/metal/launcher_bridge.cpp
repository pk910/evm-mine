//go:build darwin && cgo

// cgo compiles C++ (.cpp) files but not Objective-C++ (.mm). This shim is a
// .cpp forced to Objective-C++ via `-xobjective-c++` (see metal_darwin.go)
// that pulls in the real implementation. The build constraint keeps it out of
// non-darwin and non-cgo builds, where a stray C++ file would be an error.
#include "launcher.mm"
