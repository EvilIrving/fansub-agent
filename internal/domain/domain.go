package domain

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

func NewUUID4() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

type ReplacePair struct {
	Old string
	New string
}

// OrderedPairs preserves JSON key order so overlapping post_replace rules execute deterministically.
type OrderedPairs []ReplacePair

func (o *OrderedPairs) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*o = nil
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	delim, ok := tok.(json.Delim)
	if !ok || delim != '{' {
		return fmt.Errorf("expected JSON object for ordered pairs")
	}
	var pairs OrderedPairs
	for dec.More() {
		kTok, err := dec.Token()
		if err != nil {
			return err
		}
		key, ok := kTok.(string)
		if !ok {
			return fmt.Errorf("expected string key in ordered pairs")
		}
		var val string
		if err := dec.Decode(&val); err != nil {
			return err
		}
		pairs = append(pairs, ReplacePair{Old: key, New: val})
	}
	_, err = dec.Token()
	*o = pairs
	return err
}

func (o OrderedPairs) MarshalJSON() ([]byte, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, p := range o {
		if i > 0 {
			buf.WriteByte(',')
		}
		kb, _ := json.Marshal(p.Old)
		vb, _ := json.Marshal(p.New)
		buf.Write(kb)
		buf.WriteByte(':')
		buf.Write(vb)
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

type TermEntry struct {
	Source string `json:"source,omitempty"`
	Ko     string `json:"ko,omitempty"`
	En     string `json:"en,omitempty"`
	Zh     string `json:"zh,omitempty"`
	Raw    string `json:"-"`
	IsStr  bool   `json:"-"`
}

func (t *TermEntry) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) > 0 && trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		t.Raw = s
		t.IsStr = true
		return nil
	}
	type alias TermEntry
	var a alias
	if err := json.Unmarshal(trimmed, &a); err != nil {
		return err
	}
	*t = TermEntry(a)
	return nil
}

func (t TermEntry) MarshalJSON() ([]byte, error) {
	if t.IsStr {
		return json.Marshal(t.Raw)
	}
	type alias TermEntry
	return json.Marshal(alias(t))
}

type CastMember struct {
	Zh       string   `json:"zh"`
	Source   string   `json:"source,omitempty"`
	Ko       string   `json:"ko,omitempty"`
	En       string   `json:"en,omitempty"`
	Aliases  []string `json:"aliases,omitempty"`
	ColorASS string   `json:"color_ass,omitempty"`
}

type Glossary struct {
	Title                string       `json:"title,omitempty"`
	Show                 string       `json:"show,omitempty"`
	Lang                 string       `json:"lang,omitempty"`
	HasBurnedInSourceSub *bool        `json:"has_burned_in_source_subs,omitempty"`
	SourceSubPos         string       `json:"source_sub_pos,omitempty"`
	Cast                 []CastMember `json:"cast"`
	Terms                []TermEntry  `json:"terms"`
	PostReplace          OrderedPairs `json:"post_replace"`
	ForbiddenTerms       []string     `json:"forbidden_terms"`
}

func LoadGlossary(path string) (Glossary, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Glossary{}, err
	}
	var g Glossary
	if err := json.Unmarshal(raw, &g); err != nil {
		return Glossary{}, fmt.Errorf("parse glossary %s: %w", path, err)
	}
	return g, nil
}

func (g Glossary) CastWhitelist() []string {
	out := make([]string, 0, len(g.Cast)+3)
	for _, c := range g.Cast {
		out = append(out, c.Zh)
	}
	out = append(out, "众人", "制作组", "旁白")
	return out
}

type Meta struct {
	Path                 string  `json:"path"`
	Width                int     `json:"width"`
	Height               int     `json:"height"`
	FPS                  float64 `json:"fps"`
	FPSRational          string  `json:"fps_rational"`
	Duration             float64 `json:"duration"`
	Audio16kDuration     float64 `json:"audio_16k_duration,omitempty"`
	PTSDriftSec          float64 `json:"pts_drift_sec,omitempty"`
	ShotCount            int     `json:"shot_count,omitempty"`
	HasBurnedInSourceSub *bool   `json:"has_burned_in_source_subs,omitempty"`
	SourceSubPos         string  `json:"source_sub_pos,omitempty"`
}

type Shot struct {
	ShotID     int     `json:"shot_id"`
	Start      float64 `json:"start"`
	End        float64 `json:"end"`
	StartFrame int     `json:"start_frame,omitempty"`
	EndFrame   int     `json:"end_frame,omitempty"`
}

type ASRCue struct {
	ID        int     `json:"id"`
	Start     float64 `json:"start"`
	End       float64 `json:"end"`
	Text      string  `json:"text"`
	WordCount int     `json:"word_count,omitempty"`
}

type VoiceCandidate struct {
	Spk string  `json:"spk"`
	Sim float64 `json:"sim"`
}

type DialogueUnifiedCue struct {
	ID            int              `json:"id"`
	Start         float64          `json:"start"`
	End           float64          `json:"end"`
	Text          string           `json:"text"`
	Source        string           `json:"source,omitempty"`
	WordCount     int              `json:"word_count,omitempty"`
	ShotID        int              `json:"shot_id"`
	SpeakerZh     string           `json:"speaker_zh"`
	SpeakerSource string           `json:"speaker_source"`
	VoiceTop5     []VoiceCandidate `json:"voice_top5,omitempty"`
}

type DialogueFinalCue struct {
	ID        int     `json:"id"`
	Start     float64 `json:"start"`
	End       float64 `json:"end"`
	Source    string  `json:"source"`
	Text      string  `json:"text,omitempty"`
	SpeakerZh string  `json:"speaker_zh"`
	Zh        string  `json:"zh"`
}

type ScreenItem struct {
	Band   string    `json:"band,omitempty"`
	Start  float64   `json:"start"`
	End    float64   `json:"end"`
	Source string    `json:"source"`
	Box    []float64 `json:"box,omitempty"`
	Zh     string    `json:"zh,omitempty"`
}

type SpanItem struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

type GraphicsDoc struct {
	Screens   []ScreenItem `json:"screens"`
	Houses    []SpanItem   `json:"houses"`
	Questions []SpanItem   `json:"questions"`
}

type SubCover struct {
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	X1      int     `json:"x1"`
	Y1      int     `json:"y1"`
	X2      int     `json:"x2"`
	Y2      int     `json:"y2"`
	MidMask bool    `json:"mid_mask"`
	MtZh    string  `json:"mt_zh,omitempty"`
}

type VerifiedTermItem struct {
	Term        string `json:"term"`
	CueRef      string `json:"cue_ref"`
	Context     string `json:"context"`
	Category    string `json:"category"`
	QueryZh     string `json:"query_zh"`
	QuerySrc    string `json:"query_src"`
	SourceFixed string `json:"source_fixed"`
	AcceptedZh  string `json:"accepted_zh"`
	Status      string `json:"status"`
	Evidence    string `json:"evidence"`
}

type VerifiedTermsDoc struct {
	Show  string             `json:"show"`
	Items []VerifiedTermItem `json:"items"`
}

type WebVerifiedEntry struct {
	Raw            string `json:"raw"`
	VerifiedSource string `json:"verified_source"`
	AcceptedZh     string `json:"accepted_zh"`
}

var (
	reCry    = regexp.MustCompile(`[ㅠㅜ]{2,}`)
	reLaughK = regexp.MustCompile(`[ㅋ]{2,}`)
	reLaughH = regexp.MustCompile(`[ㅎ]{2,}`)
	reEndDot = regexp.MustCompile(`[。]+$`)
)

func ApplyPostReplace(text string, g Glossary) string {
	t := strings.TrimSpace(text)
	for _, p := range g.PostReplace {
		if p.Old != "" {
			t = strings.ReplaceAll(t, p.Old, p.New)
		}
	}
	t = reCry.ReplaceAllString(t, "呜呜")
	t = reLaughK.ReplaceAllString(t, "哈哈")
	t = reLaughH.ReplaceAllString(t, "呵呵")
	t = reEndDot.ReplaceAllString(t, "")
	return t
}

func WriteJSONAtomic(path string, v any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func WriteBytesAtomic(path string, b []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func ExtractJSONArray(raw string) ([]json.RawMessage, error) {
	cleaned := strings.TrimSpace(raw)
	if cleaned == "" {
		return nil, fmt.Errorf("empty response")
	}
	var best []json.RawMessage
	for i := 0; i < len(cleaned); i++ {
		if cleaned[i] != '[' {
			continue
		}
		var arr []json.RawMessage
		dec := json.NewDecoder(strings.NewReader(cleaned[i:]))
		if err := dec.Decode(&arr); err != nil {
			continue
		}
		if hasObjectElements(arr) {
			return arr, nil
		}
		if best == nil {
			best = arr
		}
	}
	if best != nil {
		return best, nil
	}
	snippet := cleaned
	if len(snippet) > 300 {
		snippet = snippet[:300]
	}
	return nil, fmt.Errorf("no JSON array in LLM output: %q", snippet)
}

func hasObjectElements(arr []json.RawMessage) bool {
	if len(arr) == 0 {
		return true
	}
	for _, el := range arr {
		tr := bytes.TrimSpace(el)
		if len(tr) == 0 || tr[0] != '{' {
			return false
		}
	}
	return true
}
