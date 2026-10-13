// Package metal implements the Apple Silicon (Metal) mining backend. The
// shaders in sources/ are compiled at run time by the Metal framework, so
// macOS builds need cgo but neither Xcode nor a precompiled .metallib. On
// other platforms the package only provides a provider that reports itself
// as unavailable.
package metal
