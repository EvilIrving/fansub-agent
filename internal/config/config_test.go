package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestPrecedenceAndEnvOverride(t *testing.T) {
	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	t.Setenv("FANSUB_PROFILE", "")
	t.Setenv("FANSUB_LLM_BASE_URL", "")
	t.Setenv("FANSUB_LLM_API_KEY", "")
	t.Setenv("OPENCODE_API_KEY", "")
	t.Setenv("FANSUB_LLM_MODEL", "")
	t.Setenv("ANYSEARCH_API_KEY", "")
	t.Setenv("FANSUB_GCS_BUCKET", "")
	t.Setenv("GOOGLE_CLOUD_PROJECT", "")

	if err := os.MkdirAll(filepath.Join(tmpHome, ".config", "fansub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := SaveLegacyCloud(CloudLegacyConfig{
		Project:   "leg-proj",
		GCSBucket: "gs://leg-bucket/",
		GPU:       "A100",
	}); err != nil {
		t.Fatal(err)
	}

	cfgPath := ConfigPath()
	if err := os.WriteFile(cfgPath, []byte(`{"llm":{"model":"custom-model","api_key":"json-key"},"colab":{"gcs_bucket":"json-bucket"}}`), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := Load()
	if cfg.Colab.Project != "leg-proj" {
		t.Fatalf("expected legacy project leg-proj, got %q", cfg.Colab.Project)
	}
	if cfg.Colab.GCSBucket != "json-bucket" {
		t.Fatalf("expected config.json to override legacy bucket, got %q", cfg.Colab.GCSBucket)
	}
	if cfg.LLM.Model != "custom-model" || cfg.LLM.APIKey != "json-key" {
		t.Fatalf("unexpected llm fields: %+v", cfg.LLM)
	}
	if cfg.LLM.Workers != 40 || cfg.LLM.BatchSize != 45 {
		t.Fatalf("expected defaults preserved on recursive merge: %+v", cfg.LLM)
	}

	t.Setenv("FANSUB_GCS_BUCKET", "gs://env-bucket/sub/")
	t.Setenv("FANSUB_LLM_API_KEY", "env-secret")
	cfg = Load()
	if cfg.Colab.GCSBucket != "env-bucket/sub" {
		t.Fatalf("expected normalized env bucket, got %q", cfg.Colab.GCSBucket)
	}
	if ResolveLLMAPIKey(cfg) != "env-secret" {
		t.Fatalf("expected env secret to win")
	}

	red := Redact(cfg)
	if red.LLM.APIKey != "***" {
		t.Fatalf("expected redacted api key, got %q", red.LLM.APIKey)
	}
}

func TestAuthFallbackAndInitPermissions(t *testing.T) {
	tmpHome := t.TempDir()
	t.Setenv("HOME", tmpHome)
	t.Setenv("FANSUB_LLM_API_KEY", "")
	t.Setenv("OPENCODE_API_KEY", "")

	path, err := Init(false)
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("expected mode 0600, got %v", info.Mode().Perm())
	}

	authDir := filepath.Dir(AuthJSONPath())
	if err := os.MkdirAll(authDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(AuthJSONPath(), []byte(`{"opencode-go":{"key":"pi-key"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := Load()
	if got := ResolveLLMAPIKey(cfg); got != "pi-key" {
		t.Fatalf("expected fallback auth.json key pi-key, got %q", got)
	}
}
