//go:build linux && amd64

// Package cgo links the prebuilt static library of CPU mining kernels for
// this platform. It is a package of its own because a package that imports
// "C" cannot contain Go assembly, which the callers of the kernels need.
package cgo

/*
#cgo LDFLAGS: -L${SRCDIR}/../lib/linux_amd64 -levmmine_cpu
*/
import "C"
