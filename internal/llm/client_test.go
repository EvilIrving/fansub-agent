package llm

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/EvilIrving/fansub-agent/internal/config"
)

func TestOpenAICompatibleRetriesAndHeaders(t *testing.T) {
	var attempts atomic.Int32
	seenSessions := make(map[string]bool)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		if r.Header.Get("User-Agent") != "curl/8.7.1" {
			t.Errorf("unexpected UA: %s", r.Header.Get("User-Agent"))
		}
		if r.Header.Get("Authorization") != "Bearer test-secret" {
			t.Errorf("unexpected auth: %s", r.Header.Get("Authorization"))
		}
		sess := r.Header.Get("x-opencode-session")
		if sess == "" || seenSessions[sess] {
			t.Errorf("expected fresh session UUID, got %q", sess)
		}
		seenSessions[sess] = true
		if n == 1 {
			http.Error(w, "rate limited", http.StatusTooManyRequests)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"[{\"ok\":true}]"}}]}`))
	}))
	defer srv.Close()

	got, err := CallOpenAICompatible(
		"hi", srv.URL, "test-secret", "deepseek-v4.1-flash",
		10, 0.2, "none", "curl/8.7.1", true, "x-opencode-session", 3,
	)
	if err != nil {
		t.Fatal(err)
	}
	if got != `[{"ok":true}]` {
		t.Fatalf("unexpected response: %s", got)
	}
	if attempts.Load() != 2 {
		t.Fatalf("expected 2 attempts, got %d", attempts.Load())
	}
}

func TestOpenAICompatibleFailsFastOn401(t *testing.T) {
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		http.Error(w, "unauthorized", http.StatusUnauthorized)
	}))
	defer srv.Close()

	_, err := CallOpenAICompatible("hi", srv.URL, "bad", "m", 10, 0.2, "none", "", true, "", 4)
	if err == nil {
		t.Fatal("expected error on 401")
	}
	if attempts.Load() != 1 {
		t.Fatalf("expected fail-fast (1 attempt), got %d", attempts.Load())
	}
}

func TestAnySearchBatch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req SearchQuery
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"code":0,"data":{"results":[{"title":"George Carlin","url":"https://en.wikipedia.org/wiki/George_Carlin","content":"Comedian"}],"metadata":{"total_results":1,"search_time_ms":42}}}`))
	}))
	defer srv.Close()

	t.Setenv("ANYSEARCH_API_BASE_URL", srv.URL)
	cfg := config.Default()
	cfg.Search.APIKey = "search-key"
	out := RunAnySearchBatch(cfg, []SearchQuery{{Query: "George Carlin"}}, 3, 10)
	if out == "" || len(out) < 20 {
		t.Fatalf("unexpected markdown output: %q", out)
	}
}
