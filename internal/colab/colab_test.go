package colab

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

func TestProxyRetryAndChunkedUploadSkip(t *testing.T) {
	var putCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Colab-Runtime-Proxy-Token") != "tok" {
			http.Error(w, "bad token", http.StatusForbidden)
			return
		}
		if r.Method == http.MethodPut {
			if putCalls.Add(1) == 1 {
				http.Error(w, "upstream busy", http.StatusServiceUnavailable)
				return
			}
			w.WriteHeader(http.StatusCreated)
			return
		}
		if strings.HasSuffix(r.URL.RawQuery, "content=1") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"format":"text","content":"ok"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	if err := ProxyMkdir(srv.URL, "tok", "content/test"); err != nil {
		t.Fatal(err)
	}
	if putCalls.Load() != 2 {
		t.Fatalf("expected retry on 503, got %d calls", putCalls.Load())
	}
	b, ok, err := ProxyGetBytes(srv.URL, "tok", "content/test/f.txt")
	if err != nil || !ok || string(b) != "ok" {
		t.Fatalf("unexpected ProxyGetBytes: %q ok=%v err=%v", b, ok, err)
	}
}

func TestIsRuntimeLostDetection(t *testing.T) {
	if !IsRuntimeLost(ErrRuntimeLost) {
		t.Fatal("ErrRuntimeLost should match")
	}
	tmp := t.TempDir()
	stPath := filepath.Join(tmp, "lease.json")
	_ = domain.WriteJSONAtomic(stPath, leaseState{RuntimeName: "runtimes/rt-1"})
	if _, err := os.Stat(stPath); err != nil {
		t.Fatal(err)
	}
	var loaded leaseState
	raw, _ := os.ReadFile(stPath)
	if err := json.Unmarshal(raw, &loaded); err != nil || loaded.RuntimeName != "runtimes/rt-1" {
		t.Fatalf("unexpected lease state: %+v", loaded)
	}
}

func TestEmbeddedWorkersNonEmpty(t *testing.T) {
	if len(embeddedCloudWorker) < 5000 || len(embeddedTranslateWorker) < 5000 {
		t.Fatalf("expected non-empty embedded workers: cloud=%d translate=%d", len(embeddedCloudWorker), len(embeddedTranslateWorker))
	}
}

func TestProxyDownloadFileRetriesAnd404FastFail(t *testing.T) {
	origBase := proxyDownloadRetryBase
	proxyDownloadRetryBase = time.Millisecond
	t.Cleanup(func() { proxyDownloadRetryBase = origBase })

	var dlCalls atomic.Int32
	var missingCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/files/content/ok.flac":
			n := dlCalls.Add(1)
			if n < 3 {
				http.Error(w, "busy", http.StatusServiceUnavailable)
				return
			}
			_, _ = w.Write([]byte("flac-bytes"))
		case "/files/content/missing.flac":
			missingCalls.Add(1)
			w.WriteHeader(http.StatusNotFound)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer srv.Close()

	dst := filepath.Join(t.TempDir(), "sub", "ok.flac")
	if err := ProxyDownloadFile(srv.URL, "tok", "content/ok.flac", dst); err != nil {
		t.Fatalf("expected retry success, got %v", err)
	}
	if dlCalls.Load() != 3 {
		t.Fatalf("expected 3 download attempts, got %d", dlCalls.Load())
	}
	got, err := os.ReadFile(dst)
	if err != nil || string(got) != "flac-bytes" {
		t.Fatalf("unexpected downloaded payload %q err=%v", got, err)
	}

	err = ProxyDownloadFile(srv.URL, "tok", "content/missing.flac", filepath.Join(t.TempDir(), "m.flac"))
	if !errors.Is(err, ErrRuntimeLost) {
		t.Fatalf("expected ErrRuntimeLost on 404, got %v", err)
	}
	if missingCalls.Load() != 1 {
		t.Fatalf("expected 404 not to retry, got %d calls", missingCalls.Load())
	}
}

func newTestMCPClient(endpoint string) *MCPClient {
	return &MCPClient{
		Endpoint: endpoint,
		Project:  "test-project",
		HTTP:     &http.Client{Timeout: 5 * time.Second},
		Tokens:   &TokenCache{tok: "test-tok", exp: time.Now().Add(time.Hour)},
	}
}

func TestStatusPropagatesMCPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
	}))
	defer srv.Close()

	origMCP := newCloudMCP
	newCloudMCP = func(string) *MCPClient { return newTestMCPClient(srv.URL) }
	t.Cleanup(func() { newCloudMCP = origMCP })

	if _, err := Status(config.Default()); err == nil {
		t.Fatal("expected Status to propagate ListRuntimes error")
	}
}

func TestAcquireWithGPUFallback(t *testing.T) {
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req struct {
			Params struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
		}
		_ = json.Unmarshal(raw, &req)
		w.Header().Set("Content-Type", "application/json")
		switch req.Params.Name {
		case "create_runtime":
			rtSpec := req.Params.Arguments["runtime"].(map[string]any)["runtimeSpec"].(map[string]any)
			acc := rtSpec["accelerator"].(string)
			seen = append(seen, acc)
			if acc == "H100" || acc == "A100" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"result": map[string]any{
						"isError": true,
						"content": []map[string]string{{"text": "Precondition check failed for " + acc}},
					},
				})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"result": map[string]any{
					"structuredContent": map[string]any{
						"name": "runtimes/" + strings.ToLower(acc) + "-1",
						"connectionInfo": map[string]any{
							"url":   "https://proxy.example",
							"token": "tok",
						},
					},
				},
			})
		case "create_session":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"result": map[string]any{
					"structuredContent": map[string]any{"name": "sessions/s-1"},
				},
			})
		}
	}))
	defer srv.Close()

	lease := &RuntimeLease{
		MCP:         newTestMCPClient(srv.URL),
		Variant:     "VARIANT_GPU",
		Accelerator: "H100",
	}
	chosen, err := acquireWithGPUFallback(lease, "H100")
	if err != nil {
		t.Fatalf("expected fallback to succeed, got %v", err)
	}
	if chosen != "L4" || lease.RuntimeName != "runtimes/l4-1" {
		t.Fatalf("unexpected fallback result chosen=%q runtime=%q", chosen, lease.RuntimeName)
	}
	if !reflect.DeepEqual(seen, []string{"H100", "A100", "L4"}) {
		t.Fatalf("unexpected accelerator attempt order: %v", seen)
	}
}

func TestRunPipelineDeletesKeptRuntimeWhenTrailingEpisodeSkipped(t *testing.T) {
	var deleted []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req struct {
			Params struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
		}
		_ = json.Unmarshal(raw, &req)
		if req.Params.Name == "delete_runtime" {
			if name, _ := req.Params.Arguments["name"].(string); name != "" {
				deleted = append(deleted, name)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"result":{"structuredContent":{}}}`))
	}))
	defer srv.Close()

	origMCP := newCloudMCP
	origAudio := runAudioStep
	origTr := runCloudTranslateStep
	t.Cleanup(func() {
		newCloudMCP = origMCP
		runAudioStep = origAudio
		runCloudTranslateStep = origTr
	})
	newCloudMCP = func(string) *MCPClient { return newTestMCPClient(srv.URL) }

	tmp := t.TempDir()
	ep0 := filepath.Join(tmp, "ep0")
	ep1 := filepath.Join(tmp, "ep1")
	gp := filepath.Join(tmp, "glossary.json")
	_ = domain.WriteJSONAtomic(gp, domain.Glossary{Title: "T", Lang: "en", Cast: []domain.CastMember{{Zh: "甲"}}})
	for _, wd := range []string{ep0, ep1} {
		_ = os.MkdirAll(wd, 0o755)
		_ = domain.WriteJSONAtomic(filepath.Join(wd, "meta.json"), domain.Meta{Path: filepath.Join(wd, "v.mp4"), FPS: 25})
		_ = domain.WriteJSONAtomic(filepath.Join(wd, "dialogue_unified.json"), []domain.DialogueUnifiedCue{})
	}
	// Mark ep1 as complete upfront to verify lastAudioIdx sets Keep=false on ep0.
	_ = domain.WriteBytesAtomic(filepath.Join(ep1, "cloud.done"), []byte(`{}`))
	_ = domain.WriteBytesAtomic(filepath.Join(ep1, "asr_cues.json"), []byte(`[]`))
	_ = domain.WriteBytesAtomic(filepath.Join(ep1, "vocals_16k.wav"), []byte(`x`))

	var keepFlags []bool
	runAudioStep = func(_ config.Config, opts AudioOpts) (map[string]any, error) {
		keepFlags = append(keepFlags, opts.Keep)
		return map[string]any{"workdir": opts.Workdir, "runtime": "runtimes/ep0-rt"}, nil
	}
	stopErr := errors.New("stop after audio loop check")
	runCloudTranslateStep = func(config.Config, TranslateOpts) (map[string]any, error) {
		return nil, stopErr
	}
	_, err := RunPipeline(config.Default(), PipelineOpts{Workdirs: []string{ep0, ep1}, GlossaryPath: gp})
	if !errors.Is(err, stopErr) {
		t.Fatalf("unexpected error: %v", err)
	}
	if !reflect.DeepEqual(keepFlags, []bool{false, false}) {
		t.Fatalf("expected Keep=false on ep0 when ep1 already complete, got %v", keepFlags)
	}

	// Now simulate ep1 missing cloud.done initially (Keep=true on ep0) but dynamically returning skipped=true.
	_ = os.Remove(filepath.Join(ep1, "cloud.done"))
	deleted = nil
	var seenDeletedBeforeTranslate []string
	runAudioStep = func(_ config.Config, opts AudioOpts) (map[string]any, error) {
		if opts.Workdir == ep0 {
			return map[string]any{"workdir": ep0, "runtime": "runtimes/leaked-test"}, nil
		}
		return map[string]any{"workdir": ep1, "skipped": true}, nil
	}
	runCloudTranslateStep = func(config.Config, TranslateOpts) (map[string]any, error) {
		seenDeletedBeforeTranslate = append([]string(nil), deleted...)
		return nil, stopErr
	}
	_, err = RunPipeline(config.Default(), PipelineOpts{Workdirs: []string{ep0, ep1}, GlossaryPath: gp})
	if !errors.Is(err, stopErr) {
		t.Fatalf("unexpected error: %v", err)
	}
	if !reflect.DeepEqual(seenDeletedBeforeTranslate, []string{"runtimes/leaked-test"}) {
		t.Fatalf("expected kept runtime deleted before translate, got %v", seenDeletedBeforeTranslate)
	}
}

func TestEmbeddedWorkersPythonSyntaxAndPostReplace(t *testing.T) {
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not found")
	}
	tmp := t.TempDir()
	cw := filepath.Join(tmp, "cloud_worker.py")
	tw := filepath.Join(tmp, "translate_worker.py")
	if err := os.WriteFile(cw, embeddedCloudWorker, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tw, embeddedTranslateWorker, 0o600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(py, "-m", "py_compile", cw, tw).CombinedOutput(); err != nil {
		t.Fatalf("py_compile failed: %v\n%s", err, out)
	}
	script := `import sys
sys.path.insert(0, sys.argv[1])
import translate_worker as tw
assert tw.apply_post_replace("hello foo。", {"post_replace": {"foo": "bar"}}) == "hello bar"
assert tw.apply_post_replace("plain。", {"post_replace": None}) == "plain"
assert dict(({"post_replace": None}).get("post_replace") or {}) == {}
assert dict(({"post_replace": {"a": "b"}}).get("post_replace") or {}) == {"a": "b"}
print("PY_WORKER_OK")`
	out, err := exec.Command(py, "-c", script, tmp).CombinedOutput()
	if err != nil || !strings.Contains(string(out), "PY_WORKER_OK") {
		t.Fatalf("python worker test failed: %v\n%s", err, out)
	}
}
