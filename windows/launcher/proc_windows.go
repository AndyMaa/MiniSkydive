//go:build windows

package launcher

import (
	"fmt"
	"os/exec"
	"syscall"
)

const createNoWindow = 0x08000000

func ConfigureBackgroundProcess(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: createNoWindow,
	}
}

func TerminateProcessTree(cmd *exec.Cmd) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	killCmd := exec.Command("taskkill.exe", "/T", "/F", "/PID", fmt.Sprintf("%d", cmd.Process.Pid))
	ConfigureBackgroundProcess(killCmd)
	_ = killCmd.Run()
	_ = cmd.Process.Kill()
}
