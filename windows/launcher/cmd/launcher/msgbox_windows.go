//go:build windows

package main

import (
	"syscall"
	"unsafe"
)

const (
	mbOK            = 0x00000000
	mbIconError     = 0x00000010
	mbSetForeground = 0x00010000
)

func showWindowsError(msg string) {
	user32 := syscall.NewLazyDLL("user32.dll")
	proc := user32.NewProc("MessageBoxW")
	textPtr, err1 := syscall.UTF16PtrFromString(msg)
	titlePtr, err2 := syscall.UTF16PtrFromString("MiniSkydive")
	if err1 != nil || err2 != nil {
		return
	}
	_, _, _ = proc.Call(
		0,
		uintptr(unsafe.Pointer(textPtr)),
		uintptr(unsafe.Pointer(titlePtr)),
		uintptr(mbOK|mbIconError|mbSetForeground),
	)
}
