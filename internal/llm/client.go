package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

var retriableStatus = map[int]bool{
	408: true, 429: true, 500: true, 502: true, 503: true, 504: true,
}

func NormalizeModel(model, defaultModel string) (provider, name string) {
	m := strings.TrimSpace(model)
	if m == "" {
		return "configured", defaultModel
	}
	if idx := strings.IndexByte(m, '/'); idx >= 0 {
		return strings.ToLower(strings.TrimSpace(m[:idx])), strings.TrimSpace(m[idx+1:])
	}
	return "configured", m
}

type chatReq struct {
	Model           string        `json:"model"`
	Messages        []chatMessage `json:"messages"`
	Temperature     float64       `json:"temperature"`
	ReasoningEffort string        `json:"reasoning_effort,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatResp struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

func CallOpenAICompatible(
	prompt, baseURL, apiKey, model string,
	timeoutSec int,
	temperature float64,
	reasoningEffort string,
	userAgent string,
	perRequestSessionHeader bool,
	sessionHeaderName string,
	maxRetries int,
) (string, error) {
	if timeoutSec <= 0 {
		timeoutSec = 120
	}
	if maxRetries <= 0 {
		maxRetries = 4
	}
	if userAgent == "" {
		userAgent = "curl/8.7.1"
	}
	if sessionHeaderName == "" {
		sessionHeaderName = "x-opencode-session"
	}

	payload := chatReq{
		Model:           model,
		Messages:        []chatMessage{{Role: "user", Content: prompt}},
		Temperature:     temperature,
		ReasoningEffort: reasoningEffort,
	}
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}

	client := &http.Client{Timeout: time.Duration(timeoutSec) * time.Second}
	var lastErr error

	for attempt := 0; attempt < maxRetries; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(float64(time.Second) * 1.5 * float64(attempt)))
		}
		req, err := http.NewRequest(http.MethodPost, baseURL, bytes.NewReader(bodyBytes))
		if err != nil {
			return "", err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("User-Agent", userAgent)
		if apiKey != "" {
			req.Header.Set("Authorization", "Bearer "+apiKey)
		}
		if perRequestSessionHeader {
			req.Header.Set(sessionHeaderName, domain.NewUUID4())
		}

		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		respBytes, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			lastErr = readErr
			continue
		}
		if resp.StatusCode >= 400 {
			snippet := string(respBytes)
			if len(snippet) > 240 {
				snippet = snippet[:240]
			}
			err = fmt.Errorf("HTTP %d: %s", resp.StatusCode, snippet)
			if !retriableStatus[resp.StatusCode] {
				return "", err
			}
			lastErr = err
			continue
		}

		var cr chatResp
		if err := json.Unmarshal(respBytes, &cr); err != nil {
			lastErr = err
			continue
		}
		if len(cr.Choices) == 0 {
			lastErr = fmt.Errorf("empty choices in LLM response")
			continue
		}
		return strings.TrimSpace(cr.Choices[0].Message.Content), nil
	}
	return "", fmt.Errorf("LLM call failed after %d retries: %w", maxRetries, lastErr)
}

func CallLLM(cfg config.Config, prompt, modelOverride string, timeoutSec int, temperature *float64, reasoningEffort *string) (string, error) {
	lcfg := cfg.LLM
	_, modelName := NormalizeModel(modelOverride, lcfg.Model)
	baseURL := strings.TrimSpace(lcfg.BaseURL)
	if baseURL == "" {
		baseURL = "https://opencode.ai/zen/go/v1/chat/completions"
	}
	apiKey := config.ResolveLLMAPIKey(cfg)
	temp := lcfg.Temperature
	if temperature != nil {
		temp = *temperature
	}
	effort := lcfg.ReasoningEffort
	if reasoningEffort != nil {
		effort = *reasoningEffort
	}
	if timeoutSec <= 0 {
		timeoutSec = lcfg.TimeoutSec
		if timeoutSec <= 0 {
			timeoutSec = 120
		}
	}

	isLocal := strings.HasPrefix(baseURL, "http://localhost") || strings.HasPrefix(baseURL, "http://127.0.0.1")
	if apiKey != "" || isLocal {
		return CallOpenAICompatible(
			prompt, baseURL, apiKey, modelName,
			timeoutSec, temp, effort,
			lcfg.UserAgent, lcfg.PerRequestSessionHeader, lcfg.SessionHeaderName, 4,
		)
	}

	piModel := strings.TrimSpace(modelOverride)
	if piModel == "" {
		piModel = lcfg.Model
	}
	piBin := config.ResolveBin("pi", filepath.Join(config.HomeDir(), "Library", "pnpm", "pi"))
	if piBin == "" {
		return "", fmt.Errorf("missing LLM api_key and pi CLI not found on PATH")
	}
	cmd := exec.Command(piBin, "-p", "--no-session", "--no-tools", "--model", piModel, prompt)
	cmd.Dir = "/tmp"
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("pi failed: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return strings.TrimSpace(string(out)), nil
}
