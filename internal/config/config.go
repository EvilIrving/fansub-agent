package config

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

type Profile string

const (
	ProfileAuto  Profile = "auto"
	ProfileGPU   Profile = "gpu"
	ProfileColab Profile = "colab"
	ProfileMac   Profile = "mac"
	ProfileCPU   Profile = "cpu"
)

func ParseProfile(s string) (Profile, error) {
	v := strings.ToLower(strings.TrimSpace(s))
	if v == "" {
		return ProfileAuto, nil
	}
	switch Profile(v) {
	case ProfileAuto, ProfileGPU, ProfileColab, ProfileMac, ProfileCPU:
		return Profile(v), nil
	default:
		return "", fmt.Errorf("invalid profile %q (expected auto|gpu|colab|mac|cpu)", s)
	}
}

type LLMConfig struct {
	BaseURL                 string  `json:"base_url"`
	APIKey                  string  `json:"api_key"`
	Model                   string  `json:"model"`
	Temperature             float64 `json:"temperature"`
	ReasoningEffort         string  `json:"reasoning_effort"`
	Workers                 int     `json:"workers"`
	BatchSize               int     `json:"batch_size"`
	TimeoutSec              int     `json:"timeout_sec"`
	UserAgent               string  `json:"user_agent"`
	PerRequestSessionHeader bool    `json:"per_request_session_header"`
	SessionHeaderName       string  `json:"session_header_name"`
}

type SearchConfig struct {
	Enabled    bool   `json:"enabled"`
	APIKey     string `json:"api_key"`
	MaxResults int    `json:"max_results"`
}

type AudioProfile struct {
	VocalModel string `json:"vocal_model"`
	ASRBackend string `json:"asr_backend"`
	ASRQuant   string `json:"asr_quant"`
	GPUBackend string `json:"gpu_backend"`
}

type AudioConfig struct {
	GPUProfile   AudioProfile `json:"gpu_profile"`
	LocalProfile AudioProfile `json:"local_profile"`
}

type ColabConfig struct {
	Project     string `json:"project"`
	GCSBucket   string `json:"gcs_bucket"`
	GCSPrefix   string `json:"gcs_prefix"`
	Region      string `json:"region"`
	GPU         string `json:"gpu"`
	MaxRestarts int    `json:"max_restarts"`
}

type Config struct {
	Profile string       `json:"profile"`
	LLM     LLMConfig    `json:"llm"`
	Search  SearchConfig `json:"search"`
	Audio   AudioConfig  `json:"audio"`
	Colab   ColabConfig  `json:"colab"`
}

type Hardware struct {
	OS                 string `json:"os"`
	Arch               string `json:"arch"`
	IsAppleSilicon     bool   `json:"is_apple_silicon"`
	CUDAGPU            string `json:"cuda_gpu"`
	HasCUDA            bool   `json:"has_cuda"`
	HasFFmpeg          bool   `json:"has_ffmpeg"`
	HasCrispASR        bool   `json:"has_crispasr"`
	HasAudioSeparator  bool   `json:"has_audio_separator"`
	HasVideoSubFinder  bool   `json:"has_videosubfinder"`
	HasVisionOCR       bool   `json:"has_vision_ocr"`
	HasOCR             bool   `json:"has_ocr"`
	HasSEConv          bool   `json:"has_seconv"`
	HasGCloud          bool   `json:"has_gcloud"`
	HasColab           bool   `json:"has_colab"`
	HasEmbeddedWorkers bool   `json:"has_embedded_workers"`
}

type Resolution struct {
	Requested       Profile      `json:"requested"`
	ResolvedProfile Profile      `json:"resolved_profile"`
	IsDegraded      bool         `json:"is_degraded"`
	UseColab        bool         `json:"use_colab"`
	UseLocalCUDA    bool         `json:"use_local_cuda"`
	AudioStrategy   AudioProfile `json:"audio_strategy"`
	Hardware        Hardware     `json:"hardware"`
}

type CloudLegacyConfig struct {
	Project   string `json:"project,omitempty"`
	GCSBucket string `json:"gcs_bucket,omitempty"`
	GCSPrefix string `json:"gcs_prefix,omitempty"`
	Region    string `json:"region,omitempty"`
	GPU       string `json:"gpu,omitempty"`
}

func Default() Config {
	return Config{
		Profile: string(ProfileAuto),
		LLM: LLMConfig{
			BaseURL:                 "https://opencode.ai/zen/go/v1/chat/completions",
			APIKey:                  "",
			Model:                   "deepseek-v4.1-flash",
			Temperature:             0.2,
			ReasoningEffort:         "none",
			Workers:                 40,
			BatchSize:               45,
			TimeoutSec:              120,
			UserAgent:               "curl/8.7.1",
			PerRequestSessionHeader: true,
			SessionHeaderName:       "x-opencode-session",
		},
		Search: SearchConfig{
			Enabled:    true,
			APIKey:     "",
			MaxResults: 3,
		},
		Audio: AudioConfig{
			GPUProfile: AudioProfile{
				VocalModel: "vocals_mel_band_roformer.ckpt",
				ASRBackend: "qwen3-1.7b",
				ASRQuant:   "f16",
				GPUBackend: "cuda",
			},
			LocalProfile: AudioProfile{
				VocalModel: "htdemucs.yaml",
				ASRBackend: "qwen3-1.7b",
				ASRQuant:   "q8_0",
				GPUBackend: "auto",
			},
		},
		Colab: ColabConfig{
			Project:     "",
			GCSBucket:   "",
			GCSPrefix:   "fansub-cloud-cache",
			Region:      "us-central1",
			GPU:         "H100",
			MaxRestarts: 3,
		},
	}
}

func HomeDir() string {
	h, err := os.UserHomeDir()
	if err == nil && h != "" {
		return h
	}
	return os.Getenv("HOME")
}

func ConfigPath() string {
	return filepath.Join(HomeDir(), ".config", "fansub", "config.json")
}

func LegacyCloudConfigPath() string {
	return filepath.Join(HomeDir(), ".config", "fansub-cloud.json")
}

func AuthJSONPath() string {
	return filepath.Join(HomeDir(), ".pi", "agent", "auth.json")
}

func ResolveBin(name string, extraCandidates ...string) string {
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	home := HomeDir()
	candidates := append([]string{filepath.Join(home, ".local", "bin", name)}, extraCandidates...)
	for _, c := range candidates {
		if c == "" {
			continue
		}
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c
		}
	}
	return ""
}

func NormalizeBucket(b string) string {
	b = strings.TrimSpace(b)
	b = strings.TrimPrefix(b, "gs://")
	return strings.Trim(b, "/")
}

func Init(force bool) (string, error) {
	p := ConfigPath()
	if !force {
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return "", err
	}
	cfg := Default()
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return "", err
	}
	data = append(data, '\n')
	if err := writeAtomic(p, data, 0o600); err != nil {
		return "", err
	}
	return p, nil
}

func SaveLegacyCloud(c CloudLegacyConfig) error {
	p := LegacyCloudConfigPath()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	return writeAtomic(p, append(data, '\n'), 0o600)
}

func writeAtomic(path string, data []byte, mode os.FileMode) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, mode); err != nil {
		return err
	}
	if err := os.Chmod(tmp, mode); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

func Load() Config {
	cfg := Default()

	if raw, err := os.ReadFile(LegacyCloudConfigPath()); err == nil {
		var leg CloudLegacyConfig
		if json.Unmarshal(raw, &leg) == nil {
			if leg.Project != "" {
				cfg.Colab.Project = leg.Project
			}
			if leg.GCSBucket != "" {
				cfg.Colab.GCSBucket = NormalizeBucket(leg.GCSBucket)
			}
			if leg.GCSPrefix != "" {
				cfg.Colab.GCSPrefix = strings.Trim(leg.GCSPrefix, "/")
			}
			if leg.Region != "" {
				cfg.Colab.Region = leg.Region
			}
			if leg.GPU != "" {
				cfg.Colab.GPU = leg.GPU
			}
		}
	}

	if raw, err := os.ReadFile(ConfigPath()); err == nil {
		var overlay map[string]any
		if json.Unmarshal(raw, &overlay) == nil {
			var base map[string]any
			b, _ := json.Marshal(cfg)
			_ = json.Unmarshal(b, &base)
			deepMerge(base, overlay)
			merged, _ := json.Marshal(base)
			_ = json.Unmarshal(merged, &cfg)
		}
	}

	applyEnv := func(key string, dst *string) {
		if v := strings.TrimSpace(os.Getenv(key)); v != "" {
			*dst = v
		}
	}
	applyEnv("FANSUB_PROFILE", &cfg.Profile)
	applyEnv("FANSUB_LLM_BASE_URL", &cfg.LLM.BaseURL)
	if v := strings.TrimSpace(os.Getenv("FANSUB_LLM_API_KEY")); v != "" {
		cfg.LLM.APIKey = v
	} else if v := strings.TrimSpace(os.Getenv("OPENCODE_API_KEY")); v != "" {
		cfg.LLM.APIKey = v
	}
	applyEnv("FANSUB_LLM_MODEL", &cfg.LLM.Model)
	applyEnv("ANYSEARCH_API_KEY", &cfg.Search.APIKey)
	if v := strings.TrimSpace(os.Getenv("FANSUB_GCS_BUCKET")); v != "" {
		cfg.Colab.GCSBucket = NormalizeBucket(v)
	} else {
		cfg.Colab.GCSBucket = NormalizeBucket(cfg.Colab.GCSBucket)
	}
	if v := strings.TrimSpace(os.Getenv("FANSUB_COLAB_PROJECT")); v != "" {
		cfg.Colab.Project = v
	} else if cfg.Colab.Project == "" {
		if v := strings.TrimSpace(os.Getenv("GOOGLE_CLOUD_PROJECT")); v != "" {
			cfg.Colab.Project = v
		}
	}
	return cfg
}

func deepMerge(dst, src map[string]any) {
	for k, v := range src {
		if subSrc, ok := v.(map[string]any); ok {
			if subDst, ok2 := dst[k].(map[string]any); ok2 {
				deepMerge(subDst, subSrc)
				continue
			}
		}
		if s, ok := v.(string); ok && s == "" {
			if prev, exists := dst[k].(string); exists && prev != "" {
				continue
			}
		}
		dst[k] = v
	}
}

func ResolveLLMAPIKey(cfg Config) string {
	if k := strings.TrimSpace(cfg.LLM.APIKey); k != "" {
		return k
	}
	raw, err := os.ReadFile(AuthJSONPath())
	if err != nil {
		return ""
	}
	var auth map[string]json.RawMessage
	if json.Unmarshal(raw, &auth) != nil {
		return ""
	}
	opRaw, ok := auth["opencode-go"]
	if !ok {
		return ""
	}
	var entry struct {
		Key string `json:"key"`
	}
	if json.Unmarshal(opRaw, &entry) != nil {
		return ""
	}
	return strings.TrimSpace(entry.Key)
}

func ResolveSearchConfig(cfg Config) (apiKey, baseURL string) {
	apiKey = strings.TrimSpace(cfg.Search.APIKey)
	baseURL = strings.TrimRight(strings.TrimSpace(os.Getenv("ANYSEARCH_API_BASE_URL")), "/")
	envPath := filepath.Join(HomeDir(), ".agents", "skills", "anysearch", ".env")
	if raw, err := os.ReadFile(envPath); err == nil {
		for _, ln := range strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n") {
			ln = strings.TrimSpace(ln)
			if ln == "" || strings.HasPrefix(ln, "#") {
				continue
			}
			k, v, ok := strings.Cut(ln, "=")
			if !ok {
				continue
			}
			k = strings.TrimSpace(strings.TrimPrefix(k, "\xef\xbb\xbf"))
			v = strings.Trim(strings.TrimSpace(v), `"'`)
			if k == "ANYSEARCH_API_KEY" && apiKey == "" && v != "" {
				apiKey = v
			} else if k == "ANYSEARCH_API_BASE_URL" && baseURL == "" && v != "" {
				baseURL = strings.TrimRight(v, "/")
			}
		}
	}
	if baseURL == "" {
		baseURL = "https://api.anysearch.com"
	}
	return apiKey, baseURL
}

func Redact(cfg Config) Config {
	out := cfg
	if out.LLM.APIKey != "" {
		out.LLM.APIKey = "***"
	}
	if out.Search.APIKey != "" {
		out.Search.APIKey = "***"
	}
	return out
}

func DetectHardware() Hardware {
	home := HomeDir()
	goos := runtime.GOOS
	arch := runtime.GOARCH
	osTitle := goos
	switch goos {
	case "darwin":
		osTitle = "Darwin"
	case "linux":
		osTitle = "Linux"
	}

	cudaGPU := probeCUDAGPU()
	return Hardware{
		OS:                 osTitle,
		Arch:               arch,
		IsAppleSilicon:     goos == "darwin" && arch == "arm64",
		CUDAGPU:            cudaGPU,
		HasCUDA:            cudaGPU != "",
		HasFFmpeg:          ResolveBin("ffmpeg") != "",
		HasCrispASR:        ResolveBin("crispasr") != "",
		HasAudioSeparator:  ResolveBin("audio-separator", filepath.Join(home, ".local", "share", "fansub-v2", "venv", "bin", "audio-separator")) != "",
		HasVideoSubFinder:  ResolveBin("videosubfinder") != "",
		HasVisionOCR:       ResolveBin("vision-ocr") != "",
		HasOCR:             ResolveBin("ocr") != "",
		HasSEConv:          ResolveBin("seconv") != "",
		HasGCloud:          ResolveBin("gcloud") != "",
		HasColab:           ResolveBin("colab") != "",
		HasEmbeddedWorkers: true,
	}
}

func probeCUDAGPU() string {
	nvsmi := ResolveBin("nvidia-smi")
	if nvsmi == "" {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader").Output()
	if err != nil {
		return ""
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 {
		return ""
	}
	return strings.TrimSpace(lines[0])
}

func ResolveProfile(requested string, cfg Config) (Resolution, error) {
	req, err := ParseProfile(requested)
	if err != nil {
		return Resolution{}, err
	}
	if strings.TrimSpace(requested) == "" {
		req, err = ParseProfile(cfg.Profile)
		if err != nil {
			return Resolution{}, fmt.Errorf("config.json profile: %w", err)
		}
	}
	hw := DetectHardware()
	resolved := req
	if req == ProfileAuto {
		switch {
		case hw.HasCUDA:
			resolved = ProfileGPU
		case NormalizeBucket(cfg.Colab.GCSBucket) != "" && hw.HasGCloud:
			resolved = ProfileColab
		case hw.IsAppleSilicon:
			resolved = ProfileMac
		default:
			resolved = ProfileCPU
		}
	}

	audio := cfg.Audio.LocalProfile
	if resolved == ProfileGPU || resolved == ProfileColab {
		audio = cfg.Audio.GPUProfile
	}
	return Resolution{
		Requested:       req,
		ResolvedProfile: resolved,
		IsDegraded:      resolved == ProfileMac || resolved == ProfileCPU,
		UseColab:        resolved == ProfileColab,
		UseLocalCUDA:    resolved == ProfileGPU,
		AudioStrategy:   audio,
		Hardware:        hw,
	}, nil
}
