package media

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

var (
	reSRTBlockSep = regexp.MustCompile(`\r?\n\s*\r?\n`)
	reSRTTiming   = regexp.MustCompile(`(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)`)
	reSpaces      = regexp.MustCompile(`\s+`)
)

func BuildHotwordContext(g domain.Glossary, lang string) string {
	var words []string
	seen := make(map[string]struct{})
	add := func(w string) {
		w = strings.TrimSpace(w)
		if w == "" {
			return
		}
		if _, ok := seen[w]; ok {
			return
		}
		seen[w] = struct{}{}
		words = append(words, w)
	}

	for _, c := range g.Cast {
		keys := []string{c.Source, c.Ko, c.En, c.Zh}
		if lang == "en" {
			keys = []string{c.Source, c.En}
		}
		for _, k := range keys {
			add(k)
		}
		for _, al := range c.Aliases {
			add(al)
		}
	}
	for _, t := range g.Terms {
		if t.IsStr {
			add(t.Raw)
		} else {
			cand := t.Source
			if cand == "" {
				cand = t.Ko
			}
			if cand == "" {
				cand = t.En
			}
			add(cand)
		}
	}
	if len(words) > 120 {
		words = words[:120]
	}
	return strings.Join(words, ", ")
}

func ParseSRTCues(srtPath string) ([]domain.ASRCue, error) {
	rawBytes, err := os.ReadFile(srtPath)
	if err != nil {
		return nil, err
	}
	blocks := reSRTBlockSep.Split(strings.TrimSpace(string(rawBytes)), -1)
	var cues []domain.ASRCue
	for _, blk := range blocks {
		var lines []string
		for _, l := range strings.Split(blk, "\n") {
			if s := strings.TrimSpace(l); s != "" {
				lines = append(lines, s)
			}
		}
		if len(lines) < 2 {
			continue
		}
		tsIdx := -1
		if strings.Contains(lines[1], "-->") {
			tsIdx = 1
		} else if strings.Contains(lines[0], "-->") {
			tsIdx = 0
		}
		if tsIdx < 0 {
			continue
		}
		m := reSRTTiming.FindStringSubmatch(lines[tsIdx])
		if len(m) < 9 {
			continue
		}
		h1, _ := strconv.Atoi(m[1])
		m1, _ := strconv.Atoi(m[2])
		s1, _ := strconv.Atoi(m[3])
		ms1 := parseFractionMS(m[4])
		h2, _ := strconv.Atoi(m[5])
		m2, _ := strconv.Atoi(m[6])
		s2, _ := strconv.Atoi(m[7])
		ms2 := parseFractionMS(m[8])
		st := float64(h1*3600+m1*60+s1) + ms1
		en := float64(h2*3600+m2*60+s2) + ms2
		txt := strings.TrimSpace(strings.Join(lines[tsIdx+1:], " "))
		if txt == "" || en <= st {
			continue
		}
		cues = append(cues, domain.ASRCue{
			ID:    len(cues),
			Start: math.Round(st*1000) / 1000,
			End:   math.Round(en*1000) / 1000,
			Text:  txt,
		})
	}
	return cues, nil
}

func parseFractionMS(frac string) float64 {
	for len(frac) < 3 {
		frac += "0"
	}
	v, _ := strconv.Atoi(frac[:3])
	return float64(v) / 1000.0
}

func IsPromptEchoCue(txt, ctxNorm string, ctxTerms []string) bool {
	if ctxNorm == "" {
		return false
	}
	norm := strings.Trim(reSpaces.ReplaceAllString(strings.ToLower(strings.TrimSpace(txt)), " "), " ,.;:!?")
	if norm == "" {
		return true
	}
	if len(norm) >= 8 && strings.Contains(ctxNorm, norm) {
		return true
	}
	var parts []string
	for _, p := range strings.Split(txt, ",") {
		np := strings.Trim(reSpaces.ReplaceAllString(strings.ToLower(strings.TrimSpace(p)), " "), " .")
		if np != "" {
			parts = append(parts, np)
		}
	}
	if len(parts) >= 2 {
		allMatch := true
		for _, p := range parts {
			matched := false
			for _, t := range ctxTerms {
				if p == t || (len(p) >= 4 && strings.Contains(t, p)) {
					matched = true
					break
				}
			}
			if !matched {
				allMatch = false
				break
			}
		}
		if allMatch {
			return true
		}
	}
	if strings.Contains(txt, "·") && strings.Contains(txt, ",") {
		hasSubstantive := false
		allIn := true
		for _, p := range parts {
			if len(p) >= 2 {
				hasSubstantive = true
				if !strings.Contains(ctxNorm, p) {
					allIn = false
					break
				}
			}
		}
		if hasSubstantive && allIn {
			return true
		}
	}
	return false
}

func ParseASROutputs(srtPath, jsonPath, ctx string) ([]domain.ASRCue, error) {
	cues, err := ParseSRTCues(srtPath)
	if err != nil {
		return nil, err
	}
	type tokSpan struct{ s, e float64 }
	var tokens []tokSpan
	if jsonPath != "" && fileExists(jsonPath) {
		if raw, err := os.ReadFile(jsonPath); err == nil {
			var doc struct {
				Transcription []struct {
					Tokens []struct {
						Offsets struct {
							From *int `json:"from"`
							To   *int `json:"to"`
						} `json:"offsets"`
					} `json:"tokens"`
				} `json:"transcription"`
			}
			if json.Unmarshal(raw, &doc) == nil {
				for _, seg := range doc.Transcription {
					for _, tok := range seg.Tokens {
						if tok.Offsets.From != nil && tok.Offsets.To != nil && *tok.Offsets.From >= 0 && *tok.Offsets.To >= *tok.Offsets.From {
							tokens = append(tokens, tokSpan{
								s: math.Round(float64(*tok.Offsets.From)) / 1000.0,
								e: math.Round(float64(*tok.Offsets.To)) / 1000.0,
							})
						}
					}
				}
			}
		}
	}

	ctxNorm := reSpaces.ReplaceAllString(strings.ToLower(strings.TrimSpace(ctx)), " ")
	var ctxTerms []string
	for _, w := range strings.Split(ctx, ",") {
		nw := strings.Trim(reSpaces.ReplaceAllString(strings.ToLower(strings.TrimSpace(w)), " "), " .")
		if nw != "" {
			ctxTerms = append(ctxTerms, nw)
		}
	}

	var kept []domain.ASRCue
	for _, c := range cues {
		if IsPromptEchoCue(c.Text, ctxNorm, ctxTerms) {
			continue
		}
		wc := 0
		for _, t := range tokens {
			if t.e > c.Start+0.02 && t.s < c.End-0.02 {
				wc++
			}
		}
		c.ID = len(kept)
		c.WordCount = wc
		kept = append(kept, c)
	}
	return kept, nil
}

func RunASR(workdir, glossaryPath, lang, backend string, maxLen, threads int, force bool) ([]domain.ASRCue, error) {
	if lang == "" {
		lang = "ko"
	}
	if backend == "" {
		backend = "qwen3-1.7b"
	}
	if maxLen <= 0 {
		maxLen = 44
	}
	if threads <= 0 {
		threads = 8
	}
	wd := workdir
	wav := filepath.Join(wd, "audio_16k_pts.wav")
	if !fileExists(wav) {
		return nil, fmt.Errorf("missing %s; run `fansub prep` first", wav)
	}
	cuesFile := filepath.Join(wd, "asr_cues.json")
	if !force && fileExists(cuesFile) {
		raw, err := os.ReadFile(cuesFile)
		if err == nil {
			var cues []domain.ASRCue
			if json.Unmarshal(raw, &cues) == nil {
				return cues, nil
			}
		}
	}

	var ctx string
	if glossaryPath != "" && fileExists(glossaryPath) {
		if g, err := domain.LoadGlossary(glossaryPath); err == nil {
			ctx = BuildHotwordContext(g, lang)
		}
	}

	prefix := filepath.Join(wd, "asr_raw")
	srtFile := filepath.Join(wd, "asr_raw.srt")
	jsonFile := filepath.Join(wd, "asr_raw.json")
	if force || !fileExists(srtFile) {
		crisp := config.ResolveBin("crispasr")
		if crisp == "" {
			return nil, fmt.Errorf("crispasr not found on PATH")
		}
		aligner := "auto"
		if lang == "en" {
			aligner = "wav2vec2-aligner"
		}
		args := []string{
			"--backend", backend,
			"-m", "auto:q8_0",
			"--auto-download",
			"-f", wav,
			"-l", lang,
			"-t", strconv.Itoa(threads),
			"--vad", "-vm", "firered", "-vt", "0.35", "-vp", "180", "-vsd", "200",
			"-am", aligner, "--force-aligner",
			"-sp", "-ml", strconv.Itoa(maxLen),
			"-ojf", "-osrt",
			"-of", prefix,
		}
		if ctx != "" {
			args = append(args, "--context", ctx)
		}
		out, err := exec.Command(crisp, args...).CombinedOutput()
		if err != nil {
			return nil, fmt.Errorf("crispasr failed: %w (%s)", err, strings.TrimSpace(string(out)))
		}
	}

	cues, err := ParseASROutputs(srtFile, jsonFile, ctx)
	if err != nil {
		return nil, err
	}
	if err := domain.WriteJSONAtomic(cuesFile, cues); err != nil {
		return nil, err
	}
	return cues, nil
}
