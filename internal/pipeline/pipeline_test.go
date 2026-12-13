package pipeline

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

func TestResearchAndTranslateWithBisectRecovery(t *testing.T) {
	dir := t.TempDir()
	g := domain.Glossary{
		Title: "Test Show",
		Cast:  []domain.CastMember{{Zh: "乔治·卡林", Source: "George Carlin"}},
		Terms: []domain.TermEntry{{Source: "HBO", Zh: "HBO"}},
	}
	gp := filepath.Join(dir, "glossary.json")
	if err := domain.WriteJSONAtomic(gp, g); err != nil {
		t.Fatal(err)
	}
	cues := []domain.DialogueUnifiedCue{
		{ID: 0, Start: 1.0, End: 2.5, Text: "Bill of Rights matters.", ShotID: 0, SpeakerZh: "乔治·卡林"},
		{ID: 1, Start: 3.0, End: 4.5, Text: "Hello world.", ShotID: 0, SpeakerZh: "乔治·卡林"},
	}
	if err := domain.WriteJSONAtomic(filepath.Join(dir, "dialogue_unified.json"), cues); err != nil {
		t.Fatal(err)
	}
	gfx := domain.GraphicsDoc{
		Screens: []domain.ScreenItem{{Band: "top", Start: 1.0, End: 3.0, Source: "SPECIAL RULES"}},
	}
	if err := domain.WriteJSONAtomic(filepath.Join(dir, "graphics_unified.json"), gfx); err != nil {
		t.Fatal(err)
	}

	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		prompt := body.Messages[0].Content
		var reply string
		switch {
		case strings.Contains(prompt, "挑出最需要联网检索核实的词条"):
			reply = `[{"term":"Bill of Rights","cue_ref":"0","context":"Bill of Rights matters.","category":"domain_term","query_zh":"Bill of Rights 中文","query_src":"Bill of Rights"}]`
		case strings.Contains(prompt, "终审考据员"):
			reply = `[{"term":"Bill of Rights","source_fixed":"Bill of Rights","accepted_zh":"权利法案","status":"confirmed","evidence":"wikipedia"}]`
		case strings.Contains(prompt, "主译与听译校对"):
			_, afterTarget, _ := strings.Cut(prompt, "待译 target_cues")
			targetSection, _, _ := strings.Cut(afterTarget, "后文参考")
			if strings.Contains(prompt, "共 2 条") {
				reply = `[{"id":0,"source_clean":"Bill of Rights matters.","speaker_zh":"乔治·卡林","zh":"权利法案很重要。"}]`
			} else if strings.Contains(targetSection, "Bill of Rights matters.") {
				reply = `[{"id":0,"source_clean":"Bill of Rights matters.","speaker_zh":"乔治·卡林","zh":"权利法案很重要。"}]`
			} else {
				reply = `[{"id":1,"source_clean":"Hello world.","speaker_zh":"乔治·卡林","zh":"大家好。"}]`
			}
		case strings.Contains(prompt, "终审校对"):
			reply = `[{"id":0,"speaker_zh":"乔治·卡林","zh":"权利法案很重要"},{"id":1,"speaker_zh":"乔治·卡林","zh":"大家好"}]`
		default:
			reply = `[{"idx":0,"zh":"特别规则。"}]`
		}
		resp, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"content": reply}}},
		})
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(resp)
	}))
	defer llmSrv.Close()

	searchSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"code":0,"data":{"results":[{"title":"权利法案","url":"https://zh.wikipedia.org","content":"Bill of Rights 权利法案"}],"metadata":{"total_results":1,"search_time_ms":5}}}`))
	}))
	defer searchSrv.Close()
	t.Setenv("ANYSEARCH_API_BASE_URL", searchSrv.URL)

	cfg := config.Default()
	cfg.LLM.BaseURL = llmSrv.URL
	cfg.LLM.APIKey = "k"
	cfg.Search.APIKey = "s"

	res, err := RunTranslate(cfg, dir, gp, "", 2, 10, false)
	if err != nil {
		t.Fatal(err)
	}
	if res.DialogueTranslated != 2 || res.GraphicsTranslated != 1 {
		t.Fatalf("unexpected result: %+v", res)
	}
	if _, err := os.Stat(filepath.Join(dir, "batches", "p1_000.L.json")); err != nil {
		t.Fatalf("expected binary-split cache file: %v", err)
	}
	rawFinal, err := os.ReadFile(filepath.Join(dir, "dialogue_final_zh.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rawFinal), "权利法案很重要") || strings.Contains(string(rawFinal), "重要。") {
		t.Fatalf("unexpected final zh: %s", string(rawFinal))
	}
}
