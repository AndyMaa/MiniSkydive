package launcher

import (
	"archive/zip"
	"bytes"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const (
	DefaultPort           = 8790
	DefaultStartupTimeout = 90 * time.Second
	ReadyStampFileName    = ".miniskydive_win_ready_v2"
)

// ExtractZipSafely extracts zipBytes into destDir, stripping an optional single top-level prefix
// ("MiniSkydive-Windows/") and rejecting any zip-slip path traversal entries.
func ExtractZipSafely(zipBytes []byte, destDir string, stripPrefix string) (int, error) {
	if len(zipBytes) == 0 {
		return 0, errors.New("empty zip payload")
	}
	zr, err := zip.NewReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	if err != nil {
		return 0, fmt.Errorf("invalid zip archive: %w", err)
	}
	cleanDest, err := filepath.Abs(destDir)
	if err != nil {
		return 0, err
	}
	if err := os.MkdirAll(cleanDest, 0o755); err != nil {
		return 0, err
	}

	written := 0
	for _, f := range zr.File {
		rel := filepath.ToSlash(f.Name)
		if stripPrefix != "" && strings.HasPrefix(rel, stripPrefix) {
			rel = strings.TrimPrefix(rel, stripPrefix)
		}
		rel = strings.TrimPrefix(rel, "/")
		if rel == "" {
			continue
		}
		if strings.Contains(rel, "..") {
			return written, fmt.Errorf("unsafe zip entry rejected: %s", f.Name)
		}
		outPath := filepath.Join(cleanDest, filepath.FromSlash(rel))
		absOut, err := filepath.Abs(outPath)
		if err != nil {
			return written, err
		}
		relCheck, err := filepath.Rel(cleanDest, absOut)
		if err != nil || strings.HasPrefix(relCheck, "..") {
			return written, fmt.Errorf("zip-slip entry rejected: %s", f.Name)
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(absOut, 0o755); err != nil {
				return written, err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(absOut), 0o755); err != nil {
			return written, err
		}
		rc, err := f.Open()
		if err != nil {
			return written, err
		}
		outFile, err := os.OpenFile(absOut, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
		if err != nil {
			rc.Close()
			return written, err
		}
		_, copyErr := io.Copy(outFile, rc)
		closeErr := outFile.Close()
		rc.Close()
		if copyErr != nil {
			return written, copyErr
		}
		if closeErr != nil {
			return written, closeErr
		}
		written++
	}
	return written, nil
}

// IsHealthyMiniSkydive checks whether healthURL returns HTTP 200 with a MiniSkydive JSON status payload.
func IsHealthyMiniSkydive(healthURL string, reqTimeout time.Duration) bool {
	if reqTimeout <= 0 {
		reqTimeout = 900 * time.Millisecond
	}
	client := &http.Client{
		Timeout:   reqTimeout,
		Transport: &http.Transport{Proxy: nil},
	}
	resp, err := client.Get(healthURL)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if err != nil {
		return false
	}
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 {
		return true
	}
	return bytes.Contains(trimmed, []byte(`"state"`)) || bytes.Contains(trimmed, []byte(`"active_sessions"`))
}

func formatProcessExit(err error) string {
	if err == nil {
		return "exit code 0"
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		code := exitErr.ExitCode()
		u32 := uint32(code)
		if u32 == 0xC0000135 {
			return fmt.Sprintf("exit code 0x%08X (missing Windows system DLL — please install Microsoft Visual C++ 2015-2022 Redistributable x64)", u32)
		}
		if code < 0 || u32 >= 0x80000000 {
			return fmt.Sprintf("exit code %d (0x%08X)", code, u32)
		}
		return fmt.Sprintf("exit code %d", code)
	}
	return err.Error()
}

// WaitForBrainReady polls healthURL until HTTP 200 is returned, procDone signals premature process exit,
// or timeout expires.
func WaitForBrainReady(healthURL string, timeout time.Duration, interval time.Duration, procDone <-chan error) error {
	if interval <= 0 {
		interval = 250 * time.Millisecond
	}
	deadline := time.Now().Add(timeout)
	for {
		if IsHealthyMiniSkydive(healthURL, 900*time.Millisecond) {
			return nil
		}
		if procDone != nil {
			select {
			case exitErr := <-procDone:
				if IsHealthyMiniSkydive(healthURL, 500*time.Millisecond) {
					return nil
				}
				return fmt.Errorf("local runtime process exited prematurely (%s)", formatProcessExit(exitErr))
			default:
			}
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return fmt.Errorf("timed out after %s", timeout.Round(time.Second))
		}
		waitStep := interval
		if remaining < waitStep {
			waitStep = remaining
		}
		if procDone != nil {
			timer := time.NewTimer(waitStep)
			select {
			case exitErr := <-procDone:
				timer.Stop()
				if IsHealthyMiniSkydive(healthURL, 500*time.Millisecond) {
					return nil
				}
				return fmt.Errorf("local runtime process exited prematurely (%s)", formatProcessExit(exitErr))
			case <-timer.C:
			}
		} else {
			time.Sleep(waitStep)
		}
	}
}

// WaitForHealth polls healthURL until HTTP 200 is returned or timeout expires.
func WaitForHealth(healthURL string, timeout time.Duration, interval time.Duration) bool {
	return WaitForBrainReady(healthURL, timeout, interval, nil) == nil
}

// CanBindLoopbackPort tests whether 127.0.0.1:port can be bound on this machine
// (detects both occupied ports and Windows Hyper-V / WinNAT excluded port ranges).
func CanBindLoopbackPort(port int) bool {
	if port <= 0 || port > 65535 {
		return false
	}
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		return false
	}
	_ = ln.Close()
	return true
}

// SelectRuntimePort returns preferredPort if a healthy MiniSkydive brain is already listening on it
// or if it can be bound cleanly; otherwise it automatically falls back to an available loopback port
// so Windows Hyper-V/WSL2 WinNAT port reservations or port conflicts on 8790 never break startup.
func SelectRuntimePort(preferredPort int) (port int, alreadyRunning bool, err error) {
	if preferredPort <= 0 {
		preferredPort = DefaultPort
	}
	prefHealth := fmt.Sprintf("http://127.0.0.1:%d/health", preferredPort)
	if IsHealthyMiniSkydive(prefHealth, 500*time.Millisecond) {
		return preferredPort, true, nil
	}
	if CanBindLoopbackPort(preferredPort) {
		return preferredPort, false, nil
	}
	for offset := 1; offset <= 30; offset++ {
		cand := preferredPort + offset
		if cand > 65535 {
			break
		}
		if IsHealthyMiniSkydive(fmt.Sprintf("http://127.0.0.1:%d/health", cand), 150*time.Millisecond) {
			return cand, true, nil
		}
		if CanBindLoopbackPort(cand) {
			return cand, false, nil
		}
	}
	ln, listenErr := net.Listen("tcp", "127.0.0.1:0")
	if listenErr != nil {
		return 0, false, fmt.Errorf("unable to bind any local loopback port starting from %d: %w", preferredPort, listenErr)
	}
	addr, ok := ln.Addr().(*net.TCPAddr)
	_ = ln.Close()
	if !ok || addr.Port <= 0 {
		return 0, false, fmt.Errorf("failed to resolve ephemeral loopback port")
	}
	return addr.Port, false, nil
}

// BuildPythonEnv builds a UTF-8, unbuffered environment with PYTHONPATH=<rootDir>/src and loopback proxy bypass.
func BuildPythonEnv(rootDir string) []string {
	srcDir := filepath.Join(rootDir, "src")
	pyPath := srcDir
	if existing := strings.TrimSpace(os.Getenv("PYTHONPATH")); existing != "" {
		pyPath = srcDir + string(os.PathListSeparator) + existing
	}
	return append(
		os.Environ(),
		"PYTHONPATH="+pyPath,
		"PYTHONUTF8=1",
		"PYTHONIOENCODING=utf-8",
		"PYTHONUNBUFFERED=1",
		"NO_PROXY=127.0.0.1,localhost,::1",
		"no_proxy=127.0.0.1,localhost,::1",
	)
}

// BuildBrainArgs constructs the CLI arguments for `skydive_agent.cli serve`.
func BuildBrainArgs(rootDir string, target string, port int) []string {
	if target == "" {
		target = "windows"
	}
	return []string{
		"-m", "skydive_agent.cli", "serve",
		"--config", filepath.Join(rootDir, "config.toml"),
		"--target", target,
		"--live",
		"--host", "127.0.0.1",
		"--port", fmt.Sprintf("%d", port),
	}
}

// BuildClientArgs constructs the CLI arguments for `windows/miniskydive_win.py`.
func BuildClientArgs(rootDir string, port int, ownsBackend bool) []string {
	args := []string{
		filepath.Join(rootDir, "windows", "miniskydive_win.py"),
		"--url", fmt.Sprintf("ws://127.0.0.1:%d/v1/session", port),
	}
	if ownsBackend {
		args = append(args, "--owns-backend")
	}
	return args
}

// ReadLogTail returns up to the last maxBytes of a log file aligned to a clean line boundary.
func ReadLogTail(logPath string, maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = 600
	}
	data, err := os.ReadFile(logPath)
	if err != nil || len(data) == 0 {
		return ""
	}
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) > maxBytes {
		sub := trimmed[len(trimmed)-maxBytes:]
		if idx := bytes.IndexByte(sub, '\n'); idx >= 0 && idx+1 < len(sub) {
			sub = sub[idx+1:]
		}
		trimmed = sub
	}
	return strings.TrimSpace(string(trimmed))
}

// ResolveInstallDir chooses `%LOCALAPPDATA%\Programs\MiniSkydive` on Windows.
func ResolveInstallDir() (string, error) {
	if override := strings.TrimSpace(os.Getenv("MINISKYDIVE_INSTALL_DIR")); override != "" {
		return override, nil
	}
	if localAppData := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); localAppData != "" {
		return filepath.Join(localAppData, "Programs", "MiniSkydive"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "AppData", "Local", "Programs", "MiniSkydive"), nil
}

// LaunchApp boots first-time setup if needed, ensures the local brain server is running,
// and launches the MiniSkydive Windows Floating Bar & Overlay.
func LaunchApp(rootDir string, phoneMode bool, port int) error {
	logDir := filepath.Join(rootDir, "runs")
	_ = os.MkdirAll(logDir, 0o755)

	readyStamp := filepath.Join(rootDir, ".venv", ReadyStampFileName)
	pyw := filepath.Join(rootDir, ".venv", "Scripts", "pythonw.exe")
	py := filepath.Join(rootDir, ".venv", "Scripts", "python.exe")
	bootstrapLogPath := filepath.Join(logDir, "bootstrap.log")

	if _, err := os.Stat(readyStamp); err != nil || !fileExists(py) {
		bootstrap := filepath.Join(rootDir, "runtime", "bootstrap.ps1")
		cmd := exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", bootstrap)
		cmd.Dir = rootDir
		var bf *os.File
		if f, openErr := os.OpenFile(bootstrapLogPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644); openErr == nil {
			bf = f
			cmd.Stdout = bf
			cmd.Stderr = bf
		}
		runErr := cmd.Run()
		if bf != nil {
			_ = bf.Close()
		}
		if runErr != nil {
			if tail := ReadLogTail(bootstrapLogPath, 700); tail != "" {
				return fmt.Errorf("first-launch runtime setup failed (%v).\n\nRecent bootstrap.log:\n%s", runErr, tail)
			}
			return fmt.Errorf("first-launch runtime setup failed: %w (check %s)", runErr, bootstrapLogPath)
		}
	}

	// Prefer python.exe launched with CREATE_NO_WINDOW (zero console flash AND valid log streams;
	// pythonw.exe leaves sys.stdout/sys.stderr detached on Windows which can break uvicorn/logging).
	pythonBin := py
	if !fileExists(pythonBin) {
		pythonBin = pyw
	}

	target := "windows"
	if phoneMode {
		target = "android"
	}

	activePort, alreadyRunning, portErr := SelectRuntimePort(port)
	if portErr != nil {
		return portErr
	}
	healthURL := fmt.Sprintf("http://127.0.0.1:%d/health", activePort)
	pyEnv := BuildPythonEnv(rootDir)
	brainLogPath := filepath.Join(logDir, "brain.log")
	ownsBackend := false

	if !alreadyRunning {
		if info, statErr := os.Stat(brainLogPath); statErr == nil && info.Size() > 0 {
			_ = os.Rename(brainLogPath, filepath.Join(logDir, "brain.prev.log"))
		}
		brainCmd := exec.Command(pythonBin, BuildBrainArgs(rootDir, target, activePort)...)
		brainCmd.Dir = rootDir
		brainCmd.Env = pyEnv
		var lf *os.File
		if f, err := os.OpenFile(brainLogPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644); err == nil {
			lf = f
			brainCmd.Stdout = lf
			brainCmd.Stderr = lf
		}
		ConfigureBackgroundProcess(brainCmd)
		if err := brainCmd.Start(); err != nil {
			if lf != nil {
				_ = lf.Close()
			}
			return fmt.Errorf("failed to start MiniSkydive brain: %w", err)
		}
		if lf != nil {
			_ = lf.Close()
		}

		procDone := make(chan error, 1)
		go func() {
			procDone <- brainCmd.Wait()
		}()

		if readyErr := WaitForBrainReady(healthURL, DefaultStartupTimeout, 250*time.Millisecond, procDone); readyErr != nil {
			TerminateProcessTree(brainCmd)
			// Brief pause for Windows file buffers to flush after termination.
			time.Sleep(80 * time.Millisecond)
			tail := ReadLogTail(brainLogPath, 900)
			if tail != "" {
				return fmt.Errorf("MiniSkydive local runtime failed on 127.0.0.1:%d (%v).\n\nRecent brain.log:\n%s", activePort, readyErr, tail)
			}
			if bootTail := ReadLogTail(bootstrapLogPath, 600); bootTail != "" {
				return fmt.Errorf("MiniSkydive local runtime failed on 127.0.0.1:%d (%v).\n\nRecent bootstrap.log:\n%s", activePort, readyErr, bootTail)
			}
			return fmt.Errorf("MiniSkydive local runtime did not become ready on 127.0.0.1:%d (%v; check %s)", activePort, readyErr, brainLogPath)
		}
		ownsBackend = true
	}

	if phoneMode {
		openCmd := exec.Command("cmd.exe", "/c", "start", "", fmt.Sprintf("http://127.0.0.1:%d/phone", activePort))
		ConfigureBackgroundProcess(openCmd)
		_ = openCmd.Start()
	}

	clientCmd := exec.Command(pythonBin, BuildClientArgs(rootDir, activePort, ownsBackend && !phoneMode)...)
	clientCmd.Dir = rootDir
	clientCmd.Env = pyEnv
	var cf *os.File
	if f, err := os.OpenFile(filepath.Join(logDir, "client.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		cf = f
		clientCmd.Stdout = cf
		clientCmd.Stderr = cf
	}
	ConfigureBackgroundProcess(clientCmd)
	err := clientCmd.Start()
	if cf != nil {
		_ = cf.Close()
	}
	return err
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}
