package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/EvilIrving/fansub-agent/internal/config"
)

type SearchQuery struct {
	Query      string `json:"query"`
	Tag        string `json:"tag,omitempty"`
	Zone       string `json:"zone,omitempty"`
	Language   string `json:"language,omitempty"`
	MaxResults int    `json:"max_results,omitempty"`
}

type SearchResultItem struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Content string `json:"content"`
	Snippet string `json:"snippet"`
}

type SearchResponse struct {
	Code      int    `json:"code"`
	Message   string `json:"message"`
	Error     string `json:"error"`
	RequestID string `json:"request_id"`
	Data      struct {
		Results  []SearchResultItem `json:"results"`
		Metadata struct {
			TotalResults int `json:"total_results"`
			SearchTimeMS int `json:"search_time_ms"`
		} `json:"metadata"`
	} `json:"data"`
}

func SearchSingle(baseURL, apiKey string, q SearchQuery, timeoutSec int) (SearchResponse, error) {
	if q.MaxResults < 1 {
		q.MaxResults = 1
	} else if q.MaxResults > 10 {
		q.MaxResults = 10
	}
	body, err := json.Marshal(q)
	if err != nil {
		return SearchResponse{}, err
	}
	req, err := http.NewRequest(http.MethodPost, baseURL+"/v1/search", bytes.NewReader(body))
	if err != nil {
		return SearchResponse{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Anysearch-Client", "fansub-agent/2.0")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	client := &http.Client{Timeout: time.Duration(timeoutSec) * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return SearchResponse{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return SearchResponse{}, err
	}
	var sr SearchResponse
	if jsonErr := json.Unmarshal(raw, &sr); jsonErr != nil {
		if resp.StatusCode >= 400 {
			return SearchResponse{}, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
		}
		return SearchResponse{}, jsonErr
	}
	if resp.StatusCode >= 400 || sr.Code != 0 {
		msg := sr.Error
		if msg == "" {
			msg = sr.Message
		}
		if msg == "" {
			msg = fmt.Sprintf("HTTP %d", resp.StatusCode)
		}
		return sr, fmt.Errorf("%s", msg)
	}
	return sr, nil
}

func formatSearchMarkdown(sr SearchResponse, err error) string {
	var b strings.Builder
	if err != nil {
		fmt.Fprintf(&b, "Search failed: %v", err)
		if sr.RequestID != "" {
			fmt.Fprintf(&b, " (request_id: %s)", sr.RequestID)
		}
		return b.String()
	}
	if len(sr.Data.Results) == 0 {
		return "No relevant results found."
	}
	total := sr.Data.Metadata.TotalResults
	if total == 0 {
		total = len(sr.Data.Results)
	}
	fmt.Fprintf(&b, "## Search Results (%d results, %dms)\n\n", total, sr.Data.Metadata.SearchTimeMS)
	for i, it := range sr.Data.Results {
		title := strings.TrimSpace(it.Title)
		if title == "" {
			title = "(Untitled)"
		}
		body := strings.TrimSpace(it.Content)
		if body == "" {
			body = strings.TrimSpace(it.Snippet)
		}
		fmt.Fprintf(&b, "### %d. %s\n- **URL**: %s\n- %s\n\n", i+1, title, it.URL, body)
	}
	return strings.TrimSpace(b.String())
}

func RunAnySearchBatch(cfg config.Config, queries []SearchQuery, maxResults int, timeoutSec int) string {
	if len(queries) == 0 || !cfg.Search.Enabled {
		return ""
	}
	if maxResults <= 0 {
		maxResults = cfg.Search.MaxResults
		if maxResults <= 0 {
			maxResults = 3
		}
	}
	if timeoutSec <= 0 {
		timeoutSec = 90
	}
	apiKey, baseURL := config.ResolveSearchConfig(cfg)

	var chunks []string
	for off := 0; off < len(queries); off += 5 {
		end := min(len(queries), off+5)
		batch := queries[off:end]
		parts := make([]string, len(batch))
		var wg sync.WaitGroup
		for i, q := range batch {
			wg.Add(1)
			go func(idx int, item SearchQuery) {
				defer wg.Done()
				if item.MaxResults == 0 {
					item.MaxResults = maxResults
				}
				sr, err := SearchSingle(baseURL, apiKey, item, timeoutSec)
				parts[idx] = fmt.Sprintf("## Query %d: %s\n\n%s", idx+1, item.Query, formatSearchMarkdown(sr, err))
			}(i, q)
		}
		wg.Wait()
		chunks = append(chunks, strings.Join(parts, "\n\n---\n\n"))
	}
	return strings.Join(chunks, "\n\n")
}
