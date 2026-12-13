package domain

import (
	"encoding/json"
	"testing"
)

func TestOrderedPostReplaceAndLaughs(t *testing.T) {
	raw := `{
		"title": "test",
		"terms": ["HBO", {"source": "FCC", "zh": "联邦通信委员会"}],
		"post_replace": {
			"乔治卡林": "乔治·卡林",
			"卡尔林": "卡林"
		}
	}`
	var g Glossary
	if err := json.Unmarshal([]byte(raw), &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Terms) != 2 || !g.Terms[0].IsStr || g.Terms[0].Raw != "HBO" || g.Terms[1].Zh != "联邦通信委员会" {
		t.Fatalf("unexpected terms: %+v", g.Terms)
	}
	got := ApplyPostReplace("  乔治卡林和卡尔林ㅋㅋㅋㅠㅠ。  ", g)
	want := "乔治·卡林和卡林哈哈呜呜"
	if got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestExtractJSONArraySkipsProseBrackets(t *testing.T) {
	raw := "Note: line [1] looks fine.\n```json\n[{\"id\": 0, \"zh\": \"你好\"}]\n```"
	arr, err := ExtractJSONArray(raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(arr) != 1 {
		t.Fatalf("expected 1 object, got %d", len(arr))
	}
}
