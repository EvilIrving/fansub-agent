package colab

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

const MCPURL = "https://colaboratory.googleapis.com/mcp"

var ErrRuntimeLost = errors.New("colab runtime lost")

var retriableMarkers = []string{
	"NOT_FOUND", "404", "UNAVAILABLE", "DEADLINE_EXCEEDED",
	"Connection reset", "RemoteDisconnected", "URLError", "EOF",
	"BrokenPipeError", "expired", "terminated", "deleted",
}

func IsRuntimeLost(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, ErrRuntimeLost) {
		return true
	}
	msg := err.Error()
	for _, m := range retriableMarkers {
		if strings.Contains(msg, m) {
			return true
		}
	}
	return false
}

type TokenCache struct {
	mu  sync.Mutex
	tok string
	exp time.Time
	ttl time.Duration
}

var defaultTokens = &TokenCache{ttl: 1800 * time.Second}

func (c *TokenCache) Get(forceRefresh bool) (string, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !forceRefresh && c.tok != "" && time.Now().Before(c.exp) {
		return c.tok, nil
	}
	gcloud := config.ResolveBin("gcloud")
	if gcloud == "" {
		return "", fmt.Errorf("gcloud CLI not found on PATH")
	}
	cmd := exec.Command(gcloud, "auth", "application-default", "print-access-token")
	env := os.Environ()
	if os.Getenv("CLOUDSDK_PYTHON") == "" {
		if _, err := os.Stat("/opt/homebrew/bin/python3"); err == nil {
			env = append(env, "CLOUDSDK_PYTHON=/opt/homebrew/bin/python3")
		}
	}
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("gcloud ADC failed: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	tok := strings.TrimSpace(string(out))
	if tok == "" {
		return "", fmt.Errorf("empty ADC access token from gcloud")
	}
	c.tok = tok
	c.exp = time.Now().Add(c.ttl)
	return tok, nil
}

type MCPClient struct {
	Endpoint string
	Project  string
	HTTP     *http.Client
	Tokens   *TokenCache
}

func NewMCPClient(project string) *MCPClient {
	return &MCPClient{
		Endpoint: MCPURL,
		Project:  project,
		HTTP:     &http.Client{Timeout: 200 * time.Second},
	}
}

type mcpResult struct {
	IsError           bool            `json:"isError"`
	Content           json.RawMessage `json:"content"`
	StructuredContent json.RawMessage `json:"structuredContent"`
}

func (m *MCPClient) Call(toolName string, args any, retries int) (mcpResult, error) {
	if retries <= 0 {
		retries = 3
	}
	bodyObj := map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      toolName,
			"arguments": args,
		},
	}
	bodyBytes, err := json.Marshal(bodyObj)
	if err != nil {
		return mcpResult{}, err
	}

	var lastErr error
	tc := m.Tokens
	if tc == nil {
		tc = defaultTokens
	}
	for attempt := 0; attempt < retries; attempt++ {
		tok, err := tc.Get(attempt > 0)
		if err != nil {
			return mcpResult{}, err
		}
		req, err := http.NewRequest(http.MethodPost, m.Endpoint, bytes.NewReader(bodyBytes))
		if err != nil {
			return mcpResult{}, err
		}
		req.Header.Set("Authorization", "Bearer "+tok)
		req.Header.Set("x-goog-user-project", m.Project)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept", "application/json, text/event-stream")

		resp, err := m.HTTP.Do(req)
		if err != nil {
			lastErr = err
		} else {
			raw, rerr := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if rerr != nil {
				lastErr = rerr
			} else if lastObj, perr := parseLastJSONRPC(raw); perr != nil {
				lastErr = fmt.Errorf("HTTP %d: %w (%s)", resp.StatusCode, perr, strings.TrimSpace(string(raw)))
			} else if lastObj.Error != nil {
				errTxt := string(lastObj.Error)
				if strings.Contains(errTxt, "NOT_FOUND") || strings.Contains(errTxt, "404") {
					return mcpResult{}, fmt.Errorf("%w: MCP %s: %s", ErrRuntimeLost, toolName, errTxt)
				}
				lastErr = fmt.Errorf("MCP error for %s: %s", toolName, errTxt)
			} else {
				return lastObj.Result, nil
			}
		}
		if attempt+1 < retries {
			time.Sleep(time.Duration(float64(time.Second) * 2.5 * float64(attempt+1)))
		}
	}
	return mcpResult{}, fmt.Errorf("MCP call %s failed after %d retries: %w", toolName, retries, lastErr)
}

type jsonRPCEvent struct {
	Result mcpResult       `json:"result"`
	Error  json.RawMessage `json:"error"`
}

func parseLastJSONRPC(raw []byte) (jsonRPCEvent, error) {
	var last jsonRPCEvent
	found := false
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for sc.Scan() {
		ln := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(ln, "data:") {
			ln = strings.TrimSpace(strings.TrimPrefix(ln, "data:"))
		}
		if !strings.HasPrefix(ln, "{") {
			continue
		}
		var ev jsonRPCEvent
		if json.Unmarshal([]byte(ln), &ev) == nil {
			last = ev
			found = true
		}
	}
	if !found {
		return jsonRPCEvent{}, fmt.Errorf("empty JSON-RPC payload")
	}
	return last, nil
}

type ConnectionInfo struct {
	URL        string `json:"url"`
	Token      string `json:"token"`
	ExpireTime string `json:"expireTime"`
}

type Runtime struct {
	Name           string         `json:"name"`
	ConnectionInfo ConnectionInfo `json:"connectionInfo"`
}

func (m *MCPClient) ListRuntimes() ([]Runtime, error) {
	res, err := m.Call("list_runtimes", map[string]any{}, 3)
	if err != nil {
		return nil, err
	}
	var sc struct {
		Runtimes []Runtime `json:"runtimes"`
	}
	if len(res.StructuredContent) > 0 {
		if err := json.Unmarshal(res.StructuredContent, &sc); err != nil {
			return nil, fmt.Errorf("parse list_runtimes: %w", err)
		}
	}
	return sc.Runtimes, nil
}

func (m *MCPClient) CreateRuntime(variant, accelerator, shape string) (Runtime, error) {
	if variant == "" {
		variant = "VARIANT_GPU"
	}
	if shape == "" {
		shape = "SHAPE_STANDARD"
	}
	acc := "NONE"
	if variant == "VARIANT_GPU" && accelerator != "" {
		acc = accelerator
	}
	res, err := m.Call("create_runtime", map[string]any{
		"requestId": domain.NewUUID4(),
		"runtime": map[string]any{
			"runtimeSpec": map[string]any{
				"variant":     variant,
				"accelerator": acc,
				"shape":       shape,
			},
		},
	}, 3)
	if err != nil {
		return Runtime{}, err
	}
	if res.IsError {
		return Runtime{}, fmt.Errorf("create_runtime error: %s", string(res.Content))
	}
	var rt Runtime
	if err := json.Unmarshal(res.StructuredContent, &rt); err != nil || rt.Name == "" {
		return Runtime{}, fmt.Errorf("create_runtime unexpected payload: %s", string(res.StructuredContent))
	}
	return rt, nil
}

func (m *MCPClient) GetRuntime(name string) (Runtime, error) {
	res, err := m.Call("get_runtime", map[string]any{"name": name}, 3)
	if err != nil {
		return Runtime{}, err
	}
	var rt Runtime
	if err := json.Unmarshal(res.StructuredContent, &rt); err != nil || rt.ConnectionInfo.URL == "" {
		return Runtime{}, fmt.Errorf("%w: runtime %s missing connectionInfo", ErrRuntimeLost, name)
	}
	return rt, nil
}

func (m *MCPClient) DeleteRuntime(name string, allowMissing bool) error {
	_, err := m.Call("delete_runtime", map[string]any{"name": name, "allowMissing": allowMissing}, 2)
	return err
}

func (m *MCPClient) CreateSession(runtimeName string) (string, error) {
	res, err := m.Call("create_session", map[string]any{"parent": runtimeName}, 3)
	if err != nil {
		return "", err
	}
	var sc struct {
		Name string `json:"name"`
	}
	if err := json.Unmarshal(res.StructuredContent, &sc); err != nil || sc.Name == "" {
		return "", fmt.Errorf("%w: create_session missing name: %s", ErrRuntimeLost, string(res.StructuredContent))
	}
	return sc.Name, nil
}

func (m *MCPClient) ExecuteCode(sessionName, code string) (string, error) {
	res, err := m.Call("execute_code", map[string]any{"session": sessionName, "code": code}, 3)
	if err != nil {
		return "", err
	}
	var sc struct {
		Stdout         string `json:"stdout"`
		Stderr         string `json:"stderr"`
		ExecutionError string `json:"executionError"`
	}
	_ = json.Unmarshal(res.StructuredContent, &sc)
	out := sc.Stdout + sc.Stderr
	if sc.ExecutionError != "" {
		tail := out
		if len(tail) > 1200 {
			tail = tail[len(tail)-1200:]
		}
		return out, fmt.Errorf("colab exec error: %s\n%s", sc.ExecutionError, tail)
	}
	return out, nil
}

var proxyHTTP = &http.Client{Timeout: 180 * time.Second}

func proxyDoWithRetries(reqFn func() (*http.Request, error), okStatuses map[int]bool, retries int, backoffBase float64) ([]byte, int, error) {
	var lastErr error
	for attempt := 0; attempt < retries; attempt++ {
		req, err := reqFn()
		if err != nil {
			return nil, 0, err
		}
		resp, err := proxyHTTP.Do(req)
		if err != nil {
			lastErr = err
		} else {
			body, rerr := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if okStatuses[resp.StatusCode] || (resp.StatusCode >= 200 && resp.StatusCode < 300) {
				return body, resp.StatusCode, rerr
			}
			if resp.StatusCode == 404 {
				return body, 404, fmt.Errorf("%w: proxy 404 on %s", ErrRuntimeLost, req.URL.Path)
			}
			lastErr = fmt.Errorf("proxy HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
			if resp.StatusCode != 429 && resp.StatusCode < 500 {
				return body, resp.StatusCode, lastErr
			}
		}
		if attempt+1 < retries {
			time.Sleep(time.Duration(float64(time.Second) * backoffBase * float64(attempt+1)))
		}
	}
	return nil, 0, lastErr
}

func ProxyMkdir(url, token, remoteRel string) error {
	payload, _ := json.Marshal(map[string]string{"type": "directory"})
	target := strings.TrimRight(url, "/") + "/api/contents/" + strings.TrimLeft(remoteRel, "/")
	_, _, err := proxyDoWithRetries(func() (*http.Request, error) {
		req, err := http.NewRequest(http.MethodPut, target, bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		req.Header.Set("X-Colab-Runtime-Proxy-Token", token)
		req.Header.Set("Content-Type", "application/json")
		return req, nil
	}, map[int]bool{200: true, 201: true, 409: true}, 5, 1.5)
	return err
}

func ProxyPutBytes(url, token, remoteRel string, data []byte, textMode bool) error {
	fmtName := "base64"
	content := base64.StdEncoding.EncodeToString(data)
	if textMode {
		fmtName = "text"
		content = string(data)
	}
	payload, _ := json.Marshal(map[string]string{
		"type":    "file",
		"format":  fmtName,
		"content": content,
	})
	target := strings.TrimRight(url, "/") + "/api/contents/" + strings.TrimLeft(remoteRel, "/")
	_, _, err := proxyDoWithRetries(func() (*http.Request, error) {
		req, err := http.NewRequest(http.MethodPut, target, bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		req.Header.Set("X-Colab-Runtime-Proxy-Token", token)
		req.Header.Set("Content-Type", "application/json")
		return req, nil
	}, nil, 4, 2.0)
	return err
}

func ProxyGetBytes(url, token, remoteRel string) ([]byte, bool, error) {
	target := strings.TrimRight(url, "/") + "/api/contents/" + strings.TrimLeft(remoteRel, "/") + "?content=1"
	raw, code, err := proxyDoWithRetries(func() (*http.Request, error) {
		req, err := http.NewRequest(http.MethodGet, target, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("X-Colab-Runtime-Proxy-Token", token)
		return req, nil
	}, nil, 4, 2.0)
	if code == 404 {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	var doc struct {
		Format  string `json:"format"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, false, err
	}
	if doc.Format == "base64" {
		dec, err := base64.StdEncoding.DecodeString(doc.Content)
		return dec, err == nil, err
	}
	return []byte(doc.Content), true, nil
}

func ProxyStatSize(url, token, remoteRel string) (int64, bool, error) {
	target := strings.TrimRight(url, "/") + "/api/contents/" + strings.TrimLeft(remoteRel, "/") + "?content=0"
	raw, code, err := proxyDoWithRetries(func() (*http.Request, error) {
		req, err := http.NewRequest(http.MethodGet, target, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("X-Colab-Runtime-Proxy-Token", token)
		return req, nil
	}, nil, 5, 1.5)
	if code == 404 {
		return 0, false, nil
	}
	if err != nil {
		return 0, false, err
	}
	var meta struct {
		Size *int64 `json:"size"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		return -1, true, nil
	}
	if meta.Size != nil {
		return *meta.Size, true, nil
	}
	return -1, true, nil
}

var proxyDownloadRetryBase = 2 * time.Second

func ProxyDownloadFile(url, token, remoteRel, localPath string) error {
	target := strings.TrimRight(url, "/") + "/files/" + strings.TrimLeft(remoteRel, "/")
	client := &http.Client{Timeout: 300 * time.Second}
	var lastErr error
	for attempt := 0; attempt < 4; attempt++ {
		code, err := proxyDownloadAttempt(client, target, token, remoteRel, localPath)
		if err == nil {
			return nil
		}
		lastErr = err
		if code == 404 || (code >= 400 && code < 500 && code != 429) {
			return err
		}
		if attempt < 3 {
			time.Sleep(proxyDownloadRetryBase * time.Duration(attempt+1))
		}
	}
	return lastErr
}

func proxyDownloadAttempt(client *http.Client, target, token, remoteRel, localPath string) (int, error) {
	req, err := http.NewRequest(http.MethodGet, target, nil)
	if err != nil {
		return 0, err
	}
	req.Header.Set("X-Colab-Runtime-Proxy-Token", token)
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == 404 {
		return 404, fmt.Errorf("%w: file 404 on %s", ErrRuntimeLost, remoteRel)
	}
	if resp.StatusCode >= 400 {
		return resp.StatusCode, fmt.Errorf("download %s: HTTP %d", remoteRel, resp.StatusCode)
	}
	if err := os.MkdirAll(filepath.Dir(localPath), 0o755); err != nil {
		return resp.StatusCode, err
	}
	tmp := localPath + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return resp.StatusCode, err
	}
	_, cpErr := io.Copy(f, resp.Body)
	closeErr := f.Close()
	if cpErr != nil {
		_ = os.Remove(tmp)
		return resp.StatusCode, cpErr
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		return resp.StatusCode, closeErr
	}
	return resp.StatusCode, os.Rename(tmp, localPath)
}

type leaseState struct {
	RuntimeName string  `json:"runtime_name"`
	SessionName string  `json:"session_name"`
	Variant     string  `json:"variant"`
	Accelerator string  `json:"accelerator"`
	Restarts    int     `json:"restarts"`
	UpdatedAt   float64 `json:"updated_at"`
}

type RuntimeLease struct {
	MCP             *MCPClient
	StatePath       string
	Variant         string
	Accelerator     string
	ExplicitRuntime string
	LogFn           func(string)

	RuntimeName string
	SessionName string
	ProxyURL    string
	ProxyToken  string
	Restarts    int
}

func (l *RuntimeLease) log(msg string) {
	if l.LogFn != nil {
		l.LogFn(msg)
	}
}

func (l *RuntimeLease) saveState() {
	if l.StatePath == "" {
		return
	}
	_ = domain.WriteJSONAtomic(l.StatePath, leaseState{
		RuntimeName: l.RuntimeName,
		SessionName: l.SessionName,
		Variant:     l.Variant,
		Accelerator: l.Accelerator,
		Restarts:    l.Restarts,
		UpdatedAt:   float64(time.Now().UnixNano()) / 1e9,
	})
}

func (l *RuntimeLease) tryAttach(rtName string) bool {
	if rtName == "" {
		return false
	}
	rt, err := l.MCP.GetRuntime(rtName)
	if err != nil {
		return false
	}
	sess, err := l.MCP.CreateSession(rtName)
	if err != nil {
		return false
	}
	l.RuntimeName = rtName
	l.SessionName = sess
	l.ProxyURL = strings.TrimRight(rt.ConnectionInfo.URL, "/")
	l.ProxyToken = rt.ConnectionInfo.Token
	l.log(fmt.Sprintf("Attached runtime=%s session=%s", l.RuntimeName, l.SessionName))
	l.saveState()
	return true
}

func (l *RuntimeLease) allocateFresh() error {
	l.log(fmt.Sprintf("Allocating fresh Colab runtime (%s / %s)...", l.Variant, l.Accelerator))
	rt, err := l.MCP.CreateRuntime(l.Variant, l.Accelerator, "SHAPE_STANDARD")
	if err != nil {
		return err
	}
	l.RuntimeName = rt.Name
	ci := rt.ConnectionInfo
	if ci.URL == "" {
		full, err := l.MCP.GetRuntime(l.RuntimeName)
		if err != nil {
			return err
		}
		ci = full.ConnectionInfo
	}
	sess, err := l.MCP.CreateSession(l.RuntimeName)
	if err != nil {
		return err
	}
	l.SessionName = sess
	l.ProxyURL = strings.TrimRight(ci.URL, "/")
	l.ProxyToken = ci.Token
	l.log(fmt.Sprintf("Allocated runtime=%s session=%s", l.RuntimeName, l.SessionName))
	l.saveState()
	return nil
}

func (l *RuntimeLease) Acquire() error {
	if l.ExplicitRuntime != "" && l.tryAttach(l.ExplicitRuntime) {
		return nil
	}
	if l.StatePath != "" {
		if raw, err := os.ReadFile(l.StatePath); err == nil {
			var st leaseState
			if json.Unmarshal(raw, &st) == nil && st.RuntimeName != "" {
				l.Restarts = st.Restarts
				if l.tryAttach(st.RuntimeName) {
					return nil
				}
			}
		}
	}
	return l.allocateFresh()
}

func (l *RuntimeLease) RefreshConn() (string, string, error) {
	rt, err := l.MCP.GetRuntime(l.RuntimeName)
	if err != nil {
		return "", "", err
	}
	l.ProxyURL = strings.TrimRight(rt.ConnectionInfo.URL, "/")
	l.ProxyToken = rt.ConnectionInfo.Token
	return l.ProxyURL, l.ProxyToken, nil
}

func (l *RuntimeLease) Exec(code string) (string, error) {
	out, err := l.MCP.ExecuteCode(l.SessionName, code)
	if err != nil && IsRuntimeLost(err) {
		sess, serr := l.MCP.CreateSession(l.RuntimeName)
		if serr == nil {
			l.SessionName = sess
			l.saveState()
			return l.MCP.ExecuteCode(l.SessionName, code)
		}
	}
	return out, err
}

func (l *RuntimeLease) Recover(maxRestarts int) error {
	if l.Restarts >= maxRestarts {
		return fmt.Errorf("Colab runtime failed after %d auto-restart(s); halting", maxRestarts)
	}
	old := l.RuntimeName
	l.Restarts++
	l.log(fmt.Sprintf("Colab runtime %s lost; auto-recovering (%d/%d)...", old, l.Restarts, maxRestarts))
	if old != "" {
		_ = l.MCP.DeleteRuntime(old, true)
	}
	l.ExplicitRuntime = ""
	l.RuntimeName = ""
	l.SessionName = ""
	return l.allocateFresh()
}

func (l *RuntimeLease) Release(keep bool) {
	if l.RuntimeName == "" {
		return
	}
	if keep {
		l.log("Keeping runtime alive: " + l.RuntimeName)
		l.saveState()
		return
	}
	if err := l.MCP.DeleteRuntime(l.RuntimeName, true); err != nil {
		l.log("Warning: failed deleting runtime " + l.RuntimeName + ": " + err.Error())
	} else {
		l.log("Deleted runtime: " + l.RuntimeName)
	}
	if l.StatePath != "" {
		_ = os.Remove(l.StatePath)
	}
}

func (l *RuntimeLease) UploadChunked(localPath, remoteRel string, chunkMB int) error {
	if chunkMB <= 0 {
		chunkMB = 4
	}
	data, err := os.ReadFile(localPath)
	if err != nil {
		return err
	}
	size := int64(len(data))
	remoteRel = strings.TrimLeft(remoteRel, "/")

	chk, err := l.Exec(fmt.Sprintf(`import os
p = "/%s"
print("EXISTS_OK" if (os.path.exists(p) and os.stat(p).st_size == %d) else "NEED_UPLOAD")`, remoteRel, size))
	if err == nil && strings.Contains(chk, "EXISTS_OK") {
		l.log(fmt.Sprintf("Skipping upload (exact match on runtime): %s", remoteRel))
		return nil
	}

	chunkBytes := chunkMB * 1024 * 1024
	if int(size) <= chunkBytes {
		for attempt := 0; attempt < 4; attempt++ {
			url, tok, err := l.RefreshConn()
			if err != nil {
				return err
			}
			if err := ProxyPutBytes(url, tok, remoteRel, data, false); err == nil {
				return nil
			} else if attempt == 3 {
				return err
			}
			time.Sleep(2500 * time.Millisecond)
		}
		return nil
	}

	idx := 0
	for off := 0; off < len(data); off += chunkBytes {
		end := min(len(data), off+chunkBytes)
		buf := data[off:end]
		rPart := fmt.Sprintf("%s.part_%04d", remoteRel, idx)
		idx++

		for attempt := 0; attempt < 5; attempt++ {
			url, tok, err := l.RefreshConn()
			if err != nil {
				return err
			}
			if sz, exists, sErr := ProxyStatSize(url, tok, rPart); sErr == nil && exists && sz == int64(len(buf)) {
				break
			}
			if err := ProxyPutBytes(url, tok, rPart, buf, false); err == nil {
				break
			} else if attempt == 4 {
				return fmt.Errorf("failed uploading chunk %s: %w", rPart, err)
			}
			time.Sleep(2500 * time.Millisecond)
		}
	}

	mergeOut, err := l.Exec(fmt.Sprintf(`import glob, os
parts = sorted(glob.glob("/%s.part_*"))
with open("/%s", "wb") as out:
    for p in parts:
        with open(p, "rb") as fh:
            out.write(fh.read())
        os.remove(p)
got = os.path.getsize("/%s")
assert got == %d, f"size mismatch: {got} != %d"
print("MERGE_OK", got)`, remoteRel, remoteRel, remoteRel, size, size))
	if err != nil {
		return err
	}
	if !strings.Contains(mergeOut, "MERGE_OK") {
		return fmt.Errorf("chunked merge failed on %s: %s", remoteRel, mergeOut)
	}
	return nil
}
