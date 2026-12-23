package launcher

import (
	"archive/zip"
	"bytes"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func makeZip(t *testing.T, entries map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range entries {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("create zip entry %s: %v", name, err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatalf("write zip entry %s: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("close zip: %v", err)
	}
	return buf.Bytes()
}

func TestExtractZipSafelyAndStripPrefix(t *testing.T) {
	raw := makeZip(t, map[string]string{
		"MiniSkydive-Windows/config.toml":                "[server]\nport = 8790\n",
		"MiniSkydive-Windows/windows/miniskydive_win.py": "print('ok')\n",
		"MiniSkydive-Windows/MiniSkydive.exe":            "MZ-fake",
	})
	dest := t.TempDir()
	n, err := ExtractZipSafely(raw, dest, "MiniSkydive-Windows/")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if n != 3 {
		t.Fatalf("expected 3 extracted files, got %d", n)
	}
	data, err := os.ReadFile(filepath.Join(dest, "windows", "miniskydive_win.py"))
	if err != nil || string(data) != "print('ok')\n" {
		t.Fatalf("extracted file mismatch: %v / %q", err, string(data))
	}
}

func TestExtractZipRejectsZipSlip(t *testing.T) {
	evil := makeZip(t, map[string]string{
		"MiniSkydive-Windows/../../evil.bat": "del *.*",
	})
	dest := t.TempDir()
	if _, err := ExtractZipSafely(evil, dest, "MiniSkydive-Windows/"); err == nil {
		t.Fatal("expected zip-slip path traversal to be rejected")
	}
}

func TestWaitForHealthPollsUntilReady(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if hits.Add(1) < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"state":"idle","active_sessions":1}`))
	}))
	defer srv.Close()

	if !WaitForHealth(srv.URL+"/health", 2*time.Second, 20*time.Millisecond) {
		t.Fatal("expected WaitForHealth to succeed once server returns 200")
	}
	if hits.Load() < 3 {
		t.Fatalf("expected at least 3 polls, got %d", hits.Load())
	}
}

func TestIsHealthyRejectsUnrelatedHTTP200Service(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`<html><body>Other Service</body></html>`))
	}))
	defer srv.Close()

	if IsHealthyMiniSkydive(srv.URL+"/health", 500*time.Millisecond) {
		t.Fatal("expected unrelated HTML 200 response on /health to be rejected")
	}
}

func TestWaitForBrainReadyAbortsImmediatelyOnPrematureExit(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srv.Close()

	procDone := make(chan error, 1)
	go func() {
		time.Sleep(60 * time.Millisecond)
		procDone <- errors.New("exit status 1")
	}()

	t0 := time.Now()
	err := WaitForBrainReady(srv.URL+"/health", 30*time.Second, 250*time.Millisecond, procDone)
	elapsed := time.Since(t0)
	if err == nil || !strings.Contains(err.Error(), "exited prematurely") {
		t.Fatalf("expected premature exit error, got %v", err)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("expected WaitForBrainReady to abort immediately instead of waiting 30s, took %s", elapsed)
	}
}

func TestSelectRuntimePortFallsBackWhenPreferredOccupied(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen 127.0.0.1:0: %v", err)
	}
	defer ln.Close()
	occupiedPort := ln.Addr().(*net.TCPAddr).Port

	selected, alreadyRunning, selErr := SelectRuntimePort(occupiedPort)
	if selErr != nil {
		t.Fatalf("SelectRuntimePort failed: %v", selErr)
	}
	if alreadyRunning {
		t.Fatal("expected occupied non-MiniSkydive socket not to report alreadyRunning")
	}
	if selected == occupiedPort || selected <= 0 {
		t.Fatalf("expected fallback port != %d, got %d", occupiedPort, selected)
	}
}

func TestSelectRuntimePortReusesExistingHealthyMiniSkydive(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen 127.0.0.1:0: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	srv := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/health" {
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"state":"idle","active_sessions":1}`))
				return
			}
			w.WriteHeader(http.StatusNotFound)
		}),
	}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	selected, alreadyRunning, selErr := SelectRuntimePort(port)
	if selErr != nil {
		t.Fatalf("SelectRuntimePort failed: %v", selErr)
	}
	if !alreadyRunning || selected != port {
		t.Fatalf("expected existing MiniSkydive port %d (alreadyRunning=true), got port=%d alreadyRunning=%v", port, selected, alreadyRunning)
	}
}

func TestBuildBrainClientArgsAndPythonEnv(t *testing.T) {
	bArgs := BuildBrainArgs(`C:\MiniSkydive`, "android", 8791)
	if len(bArgs) != 12 || bArgs[6] != "android" || bArgs[11] != "8791" {
		t.Fatalf("unexpected brain args: %#v", bArgs)
	}
	cArgsShared := BuildClientArgs(`C:\MiniSkydive`, 8791, false)
	if len(cArgsShared) != 3 || cArgsShared[2] != "ws://127.0.0.1:8791/v1/session" {
		t.Fatalf("unexpected shared client args: %#v", cArgsShared)
	}
	cArgsOwned := BuildClientArgs(`C:\MiniSkydive`, 8791, true)
	if len(cArgsOwned) != 4 || cArgsOwned[3] != "--owns-backend" {
		t.Fatalf("unexpected owned client args: %#v", cArgsOwned)
	}
	env := strings.Join(BuildPythonEnv(`C:\MiniSkydive`), "\n")
	if !strings.Contains(env, "PYTHONPATH=") || !strings.Contains(env, "NO_PROXY=127.0.0.1,localhost,::1") {
		t.Fatalf("expected PYTHONPATH and NO_PROXY in BuildPythonEnv, got:\n%s", env)
	}
}

func TestWaitForHealthTimeoutReturnsFalseAndReadLogTail(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	if WaitForHealth(srv.URL+"/health", 80*time.Millisecond, 20*time.Millisecond) {
		t.Fatal("expected WaitForHealth to return false on 500 timeout")
	}

	logFile := filepath.Join(t.TempDir(), "brain.log")
	_ = os.WriteFile(logFile, []byte("line-1\nline-2\nTraceback: boom on port 8790\n"), 0o644)
	tail := ReadLogTail(logFile, 28)
	if tail != "Traceback: boom on port 8790" {
		t.Fatalf("unexpected log tail: %q", tail)
	}
}

func TestLivePythonBrainStartupWithPortConflictFallback(t *testing.T) {
	pyBin := strings.TrimSpace(os.Getenv("MINISKYDIVE_TEST_PYTHON"))
	if pyBin == "" {
		t.Skip("MINISKYDIVE_TEST_PYTHON not set; skipping live Python brain integration test")
	}
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve repoRoot: %v", err)
	}

	// Simulate Windows Hyper-V/WinNAT or third-party app occupying preferred port!
	blocker, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen blocker: %v", err)
	}
	defer blocker.Close()
	blockedPort := blocker.Addr().(*net.TCPAddr).Port

	activePort, alreadyRunning, err := SelectRuntimePort(blockedPort)
	if err != nil {
		t.Fatalf("SelectRuntimePort failed: %v", err)
	}
	if alreadyRunning || activePort == blockedPort {
		t.Fatalf("expected fallback away from blocked port %d, got %d (alreadyRunning=%v)", blockedPort, activePort, alreadyRunning)
	}

	logPath := filepath.Join(t.TempDir(), "brain.log")
	lf, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		t.Fatalf("open brain.log: %v", err)
	}
	args := []string{
		"-m", "skydive_agent.cli", "serve",
		"--config", filepath.Join(repoRoot, "config.toml"),
		"--target", "windows",
		"--dry-run",
		"--asr-mode", "mock",
		"--vad-backend", "energy",
		"--host", "127.0.0.1",
		"--port", fmt.Sprintf("%d", activePort),
	}
	cmd := exec.Command(pyBin, args...)
	cmd.Dir = repoRoot
	cmd.Env = BuildPythonEnv(repoRoot)
	cmd.Stdout = lf
	cmd.Stderr = lf
	ConfigureBackgroundProcess(cmd)
	if err := cmd.Start(); err != nil {
		_ = lf.Close()
		t.Fatalf("start python brain: %v", err)
	}
	_ = lf.Close()
	defer TerminateProcessTree(cmd)

	procDone := make(chan error, 1)
	go func() { procDone <- cmd.Wait() }()

	healthURL := fmt.Sprintf("http://127.0.0.1:%d/health", activePort)
	if err := WaitForBrainReady(healthURL, 45*time.Second, 200*time.Millisecond, procDone); err != nil {
		t.Fatalf("live Python brain failed to become ready on fallback port %d: %v\nbrain.log:\n%s", activePort, err, ReadLogTail(logPath, 1200))
	}
	logTail := ReadLogTail(logPath, 1200)
	if !strings.Contains(logTail, "[MiniSkydive] Booting local runtime") {
		t.Fatalf("expected immediate boot heartbeat in brain.log, got:\n%s", logTail)
	}
}
