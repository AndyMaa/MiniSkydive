//go:build !windows

package launcher

import "os/exec"

func ConfigureBackgroundProcess(_ *exec.Cmd) {}

func TerminateProcessTree(cmd *exec.Cmd) {
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}
