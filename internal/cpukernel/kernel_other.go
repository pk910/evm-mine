//go:build !(cgo && linux && amd64)

package cpukernel

// No kernel library is linked in this build: usable stays empty, Available
// reports false and callers keep their scalar code.
