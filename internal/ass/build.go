package ass

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/EvilIrving/fansub-agent/internal/domain"
)

var DefaultPalette = []string{
	"&H8CE4FF&", "&HFFC888&", "&HA8F0B0&", "&HFFB4D8&",
	"&H98D8FF&", "&HB8E8A0&", "&HFFD6A5&", "&HD8B8FF&",
}

var (
	reLeadSpeaker = regexp.MustCompile(`^【[^】]+】\s*`)
	reDashSplit   = regexp.MustCompile(`\s*[-—]+\s*`)
	reMultiSpace  = regexp.MustCompile(`\s+`)
	reSourceBadge = regexp.MustCompile(`^\s*\[?[^|\]:：/]{1,16}\]?\s*[|｜]\s*`)
)

type BuildResult struct {
	OutASS          string `json:"out_ass"`
	Mode            string `json:"mode"`
	SourceSub       string `json:"source_sub"`
	SourceSubEvents int    `json:"source_sub_events"`
	TotalEvents     int    `json:"total_events"`
	Overlaps        int    `json:"overlaps"`
	Errors          int    `json:"errors"`
}

func BuildSpeakerColors(g domain.Glossary) map[string]string {
	colors := make(map[string]string, len(g.Cast)+3)
	for i, c := range g.Cast {
		col := c.ColorASS
		if col == "" {
			col = DefaultPalette[i%len(DefaultPalette)]
		}
		colors[c.Zh] = col
	}
	defaults := map[string]string{
		"众人":  "&HD8E4EE&",
		"制作组": "&HD8D8D8&",
		"旁白":  "&HE2E2E2&",
	}
	for k, v := range defaults {
		if _, ok := colors[k]; !ok {
			colors[k] = v
		}
	}
	return colors
}

func FormatSpeakerDialogue(text, speaker string, colors map[string]string, g domain.Glossary) (string, error) {
	cleanZh := reLeadSpeaker.ReplaceAllString(domain.ApplyPostReplace(text, g), "")
	cleanZh = strings.TrimSpace(cleanZh)
	if strings.Contains(speaker, "/") {
		var parts []string
		for _, p := range strings.Split(speaker, "/") {
			if tp := strings.TrimSpace(p); tp != "" {
				parts = append(parts, tp)
			}
		}
		if len(parts) == 0 {
			return "", fmt.Errorf("empty dual speaker %q", speaker)
		}
		stripped := strings.TrimSpace(strings.TrimLeft(cleanZh, "-— "))
		segs := reDashSplit.Split(stripped, 2)
		if len(parts) >= 2 && len(segs) == 2 && segs[0] != "" && segs[1] != "" {
			c1 := colors[parts[0]]
			if c1 == "" {
				c1 = "&H90E4FF&"
			}
			c2 := colors[parts[1]]
			if c2 == "" {
				c2 = "&H90E4FF&"
			}
			t1 := strings.TrimRight(segs[0], "。")
			t2 := strings.TrimRight(segs[1], "。")
			return fmt.Sprintf(`{\fs38\c%s}【%s】{\r\fs44}%s  {\fs38\c%s}【%s】{\r\fs44}%s`, c1, parts[0], t1, c2, parts[1], t2), nil
		}
		speaker = parts[0]
	}
	col, ok := colors[speaker]
	if !ok {
		return "", fmt.Errorf("non-canonical speaker %q is not in glossary whitelist", speaker)
	}
	return fmt.Sprintf(`{\fs39\c%s}【%s】{\r\fs45}%s`, col, speaker, cleanZh), nil
}

func cleanSourceLine(src string) string {
	s := reMultiSpace.ReplaceAllString(strings.TrimSpace(src), " ")
	return strings.TrimSpace(reSourceBadge.ReplaceAllString(s, ""))
}

func detectHasBurnedInSourceSubs(wd string, g domain.Glossary, meta domain.Meta, dialogueCount int) bool {
	if g.HasBurnedInSourceSub != nil {
		return *g.HasBurnedInSourceSub
	}
	if meta.HasBurnedInSourceSub != nil {
		return *meta.HasBurnedInSourceSub
	}
	files, _ := filepath.Glob(filepath.Join(wd, "ocr_*.json"))
	sourceCues := 0
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		var rows []struct {
			Role  string `json:"role"`
			Lines []any  `json:"lines"`
		}
		if json.Unmarshal(raw, &rows) != nil {
			continue
		}
		for _, r := range rows {
			if r.Role == "source_sub" && len(r.Lines) > 0 {
				sourceCues++
			}
		}
	}
	threshold := max(15, int(0.25*float64(dialogueCount)))
	return dialogueCount > 0 && sourceCues >= threshold
}

func resolveSourceSubMode(requested, mode, wd string, g domain.Glossary, meta domain.Meta, dialogueCount int) string {
	if mode == "supplement" {
		return "none"
	}
	req := strings.ToLower(strings.TrimSpace(requested))
	if req == "" {
		req = "auto"
	}
	if req == "none" || req == "above" || req == "top" {
		return req
	}
	pref := strings.ToLower(strings.TrimSpace(g.SourceSubPos))
	if pref == "" {
		pref = strings.ToLower(strings.TrimSpace(meta.SourceSubPos))
	}
	if pref == "none" || pref == "above" || pref == "top" {
		return pref
	}
	if detectHasBurnedInSourceSubs(wd, g, meta, dialogueCount) {
		return "none"
	}
	return "above"
}

func resolveLayerOverlaps(events []Event) []Event {
	if len(events) == 0 {
		return nil
	}
	sort.SliceStable(events, func(i, j int) bool {
		if events[i].StartMS != events[j].StartMS {
			return events[i].StartMS < events[j].StartMS
		}
		return events[i].EndMS < events[j].EndMS
	})
	var out []Event
	for _, ev := range events {
		if len(out) > 0 && ev.StartMS < out[len(out)-1].EndMS {
			prev := &out[len(out)-1]
			boundary := ev.StartMS
			if prev.StartMS+120 > boundary {
				boundary = prev.StartMS + 120
			}
			prev.EndMS = boundary
			ev.StartMS = boundary
			if prev.EndMS <= prev.StartMS {
				out = out[:len(out)-1]
			}
		}
		if ev.EndMS-ev.StartMS >= 100 {
			out = append(out, ev)
		}
	}
	return out
}

func RunBuild(workdir, glossaryPath, outASS, mode, sourceSub, title string) (BuildResult, error) {
	wd := workdir
	metaBytes, err := os.ReadFile(filepath.Join(wd, "meta.json"))
	if err != nil {
		return BuildResult{}, fmt.Errorf("read meta.json: %w", err)
	}
	var meta domain.Meta
	if err := json.Unmarshal(metaBytes, &meta); err != nil {
		return BuildResult{}, err
	}
	fps := meta.FPS
	if fps <= 0 {
		fps = 29.97
	}

	g, err := domain.LoadGlossary(glossaryPath)
	if err != nil {
		return BuildResult{}, err
	}

	dlgBytes, err := os.ReadFile(filepath.Join(wd, "dialogue_final_zh.json"))
	if err != nil {
		return BuildResult{}, fmt.Errorf("read dialogue_final_zh.json: %w", err)
	}
	var dialogues []domain.DialogueFinalCue
	if err := json.Unmarshal(dlgBytes, &dialogues); err != nil {
		return BuildResult{}, err
	}

	var graphics domain.GraphicsDoc
	if gfxBytes, err := os.ReadFile(filepath.Join(wd, "graphics_final_zh.json")); err == nil {
		_ = json.Unmarshal(gfxBytes, &graphics)
	}

	var subcovers []domain.SubCover
	if scBytes, err := os.ReadFile(filepath.Join(wd, "subcovers.json")); err == nil {
		_ = json.Unmarshal(scBytes, &subcovers)
	}

	switch mode {
	case "", "auto":
		if len(subcovers) > 0 {
			mode = "cover"
		} else {
			mode = "raw"
		}
	case "raw", "cover", "supplement":
	default:
		return BuildResult{}, fmt.Errorf("invalid mode %q (expected auto|raw|cover|supplement)", mode)
	}
	if ss := strings.ToLower(strings.TrimSpace(sourceSub)); ss != "" && ss != "auto" && ss != "above" && ss != "top" && ss != "none" {
		return BuildResult{}, fmt.Errorf("invalid source-sub %q (expected auto|above|top|none)", sourceSub)
	}
	resolvedSrcSub := resolveSourceSubMode(sourceSub, mode, wd, g, meta, len(dialogues))
	colors := BuildSpeakerColors(g)

	docTitle := strings.TrimSpace(title)
	if docTitle == "" {
		docTitle = g.Title
	}
	doc := NewDocument(docTitle)
	dlgMarginV := "34"
	if resolvedSrcSub == "above" {
		dlgMarginV = "26"
	}
	doc.Styles = append(doc.Styles,
		Style{
			Name: "SubCover", Fontname: "Hiragino Sans GB", Fontsize: "40",
			PrimaryColour: "&H000D0D0D&", SecondaryColour: "&H000000FF&",
			OutlineColour: "&H00000000&", BackColour: "&H00000000&",
			Bold: "0", Italic: "0", Underline: "0", StrikeOut: "0",
			ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
			BorderStyle: "1", Outline: "0", Shadow: "0", Alignment: "7",
			MarginL: "0", MarginR: "0", MarginV: "0", Encoding: "1",
		},
		Style{
			Name: "Dialogue", Fontname: "Hiragino Sans GB", Fontsize: "45",
			PrimaryColour: "&H00FFFFFF&", SecondaryColour: "&H000000FF&",
			OutlineColour: "&H00101010&", BackColour: "&H88000000&",
			Bold: "-1", Italic: "0", Underline: "0", StrikeOut: "0",
			ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
			BorderStyle: "1", Outline: "3.2", Shadow: "1.2", Alignment: "2",
			MarginL: "140", MarginR: "140", MarginV: dlgMarginV, Encoding: "1",
		},
		Style{
			Name: "SourceSubAbove", Fontname: "Hiragino Sans GB", Fontsize: "29",
			PrimaryColour: "&H00DCE8F2&", SecondaryColour: "&H000000FF&",
			OutlineColour: "&H00101216&", BackColour: "&H84000000&",
			Bold: "-1", Italic: "0", Underline: "0", StrikeOut: "0",
			ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
			BorderStyle: "1", Outline: "2.3", Shadow: "1", Alignment: "2",
			MarginL: "150", MarginR: "150", MarginV: "80", Encoding: "1",
		},
		Style{
			Name: "SourceSubTop", Fontname: "Hiragino Sans GB", Fontsize: "30",
			PrimaryColour: "&H00DCE8F2&", SecondaryColour: "&H000000FF&",
			OutlineColour: "&H00101216&", BackColour: "&H84000000&",
			Bold: "-1", Italic: "0", Underline: "0", StrikeOut: "0",
			ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
			BorderStyle: "1", Outline: "2.4", Shadow: "1", Alignment: "8",
			MarginL: "180", MarginR: "180", MarginV: "32", Encoding: "1",
		},
		Style{
			Name: "NameCard", Fontname: "Hiragino Sans GB", Fontsize: "34",
			PrimaryColour: "&H0090E4FF&", SecondaryColour: "&H000000FF&",
			OutlineColour: "&H00101014&", BackColour: "&H90000000&",
			Bold: "-1", Italic: "0", Underline: "0", StrikeOut: "0",
			ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
			BorderStyle: "1", Outline: "3.2", Shadow: "1.4", Alignment: "1",
			MarginL: "76", MarginR: "80", MarginV: "380", Encoding: "1",
		},
		Style{
			Name: "ScreenCard", Fontname: "Hiragino Sans GB", Fontsize: "37",
			PrimaryColour: "&H00C8F2FF&", SecondaryColour: "&H000000FF&",
			OutlineColour: "&H00121216&", BackColour: "&H92000000&",
			Bold: "-1", Italic: "0", Underline: "0", StrikeOut: "0",
			ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
			BorderStyle: "1", Outline: "3.4", Shadow: "1.5", Alignment: "8",
			MarginL: "90", MarginR: "90", MarginV: "48", Encoding: "1",
		},
	)

	type span struct{ s, e int64 }
	var lowerCards, topCards []span
	for _, h := range graphics.Houses {
		lowerCards = append(lowerCards, span{int64(math.Round(h.Start * 1000)), int64(math.Round(h.End * 1000))})
	}
	for _, q := range graphics.Questions {
		lowerCards = append(lowerCards, span{int64(math.Round(q.Start * 1000)), int64(math.Round(q.End * 1000))})
	}
	for _, sc := range graphics.Screens {
		bx := sc.Box
		if len(bx) < 4 {
			bx = []float64{460, 120, 1460, 220}
		}
		stMS, enMS := int64(math.Round(sc.Start*1000)), int64(math.Round(sc.End*1000))
		if bx[3] >= 850 {
			lowerCards = append(lowerCards, span{stMS, enMS})
		}
		if bx[1] <= 140 {
			topCards = append(topCards, span{stMS, enMS})
		}
	}

	layers := make(map[int][]Event)

	if mode == "cover" {
		for _, sc := range subcovers {
			lyr := 1
			if sc.MidMask {
				lyr = 0
			}
			x1 := max(80, sc.X1-10)
			x2 := min(1840, sc.X2+10)
			y1 := sc.Y1 - 4
			y2 := sc.Y2 + 4
			if !sc.MidMask {
				y1 = max(958, y1)
				y2 = min(1062, y2)
			}
			txt := fmt.Sprintf(`{\an7\pos(0,0)\1c&H0C0C0C&\1a&H00&\blur6\p1}m %d %d l %d %d l %d %d l %d %d{\p0}`, x1, y1, x2, y1, x2, y2, x1, y2)
			layers[lyr] = append(layers[lyr], Event{
				Layer: lyr, StartMS: int64(math.Round(sc.Start * 1000)), EndMS: int64(math.Round(sc.End * 1000)),
				Style: "SubCover", Name: "SubCover", Effect: "mask", Text: txt,
			})
		}
	}

	if mode != "supplement" {
		for _, c := range dialogues {
			if strings.TrimSpace(c.Zh) == "" {
				continue
			}
			spk := strings.TrimSpace(c.SpeakerZh)
			if spk == "" {
				return BuildResult{}, fmt.Errorf("dialogue id=%d missing speaker_zh", c.ID)
			}
			var normParts []string
			if strings.Contains(spk, "/") {
				for _, p := range strings.Split(spk, "/") {
					if np := domain.ApplyPostReplace(p, g); np != "" {
						normParts = append(normParts, np)
					}
				}
			} else {
				normParts = []string{domain.ApplyPostReplace(spk, g)}
			}
			normSpk := strings.Join(normParts, " / ")
			disp, err := FormatSpeakerDialogue(c.Zh, normSpk, colors, g)
			if err != nil {
				return BuildResult{}, err
			}
			stMS := int64(math.Round(c.Start * 1000))
			enMS := int64(math.Round(c.End * 1000))
			layers[2] = append(layers[2], Event{
				Layer: 2, StartMS: stMS, EndMS: enMS,
				Style: "Dialogue", Name: normSpk, Text: disp,
			})

			if resolvedSrcSub == "above" || resolvedSrcSub == "top" {
				rawSrc := c.Source
				if rawSrc == "" {
					rawSrc = c.Text
				}
				srcTxt := cleanSourceLine(rawSrc)
				if srcTxt != "" {
					cuePos := resolvedSrcSub
					if resolvedSrcSub == "above" {
						hasLower := false
						for _, sp := range lowerCards {
							if min(enMS, sp.e)-max(stMS, sp.s) >= 120 {
								hasLower = true
								break
							}
						}
						if hasLower {
							hasTop := false
							for _, sp := range topCards {
								if min(enMS, sp.e)-max(stMS, sp.s) >= 120 {
									hasTop = true
									break
								}
							}
							if !hasTop {
								cuePos = "top"
							}
						}
					}
					styleName := "SourceSubAbove"
					if cuePos == "top" {
						styleName = "SourceSubTop"
					}
					layers[6] = append(layers[6], Event{
						Layer: 6, StartMS: stMS, EndMS: enMS,
						Style: styleName, Name: normSpk, Effect: "source_" + cuePos, Text: srcTxt,
					})
				}
			}
		}
	}

	for _, sc := range graphics.Screens {
		szh := domain.ApplyPostReplace(sc.Zh, g)
		if szh == "" {
			continue
		}
		bx := sc.Box
		if len(bx) < 4 {
			bx = []float64{460, 120, 1460, 220}
		}
		cx := int(math.Round(math.Max(220, math.Min(1700, 0.5*(bx[0]+bx[2])))))
		var txt string
		switch {
		case bx[1] >= 700:
			capY := 936
			if resolvedSrcSub == "above" {
				capY = 900
			}
			py := min(capY, int(math.Round(bx[3]+10)))
			txt = fmt.Sprintf(`{\an8\pos(%d,%d)\fad(140,140)\fs36}%s`, cx, py, szh)
		case bx[1] > 150:
			floorY := 46
			if resolvedSrcSub == "top" {
				floorY = 82
			}
			py := max(floorY, int(math.Round(bx[1]-12)))
			txt = fmt.Sprintf(`{\an2\pos(%d,%d)\fad(140,140)}%s`, cx, py, szh)
		default:
			baseY := int(math.Round(bx[3] + 12))
			if resolvedSrcSub == "top" && baseY < 84 {
				baseY = 84
			}
			py := min(680, baseY)
			txt = fmt.Sprintf(`{\an8\pos(%d,%d)\fad(140,140)}%s`, cx, py, szh)
		}
		layers[5] = append(layers[5], Event{
			Layer: 5, StartMS: int64(math.Round(sc.Start * 1000)), EndMS: int64(math.Round(sc.End * 1000)),
			Style: "ScreenCard", Name: "ScreenText", Effect: "screen_card", Text: txt,
		})
	}

	var lyrKeys []int
	for k := range layers {
		lyrKeys = append(lyrKeys, k)
	}
	sort.Ints(lyrKeys)
	var allEvents []Event
	for _, k := range lyrKeys {
		allEvents = append(allEvents, resolveLayerOverlaps(layers[k])...)
	}
	if len(allEvents) == 0 {
		return BuildResult{}, fmt.Errorf("no events produced for %s", outASS)
	}
	sort.SliceStable(allEvents, func(i, j int) bool {
		if allEvents[i].StartMS != allEvents[j].StartMS {
			return allEvents[i].StartMS < allEvents[j].StartMS
		}
		if allEvents[i].Layer != allEvents[j].Layer {
			return allEvents[i].Layer < allEvents[j].Layer
		}
		return allEvents[i].EndMS < allEvents[j].EndMS
	})
	for i := range allEvents {
		allEvents[i].StartMS = StoreMS(allEvents[i].StartMS)
		allEvents[i].EndMS = StoreMS(allEvents[i].EndMS)
		allEvents[i].StartRaw = FormatTime(allEvents[i].StartMS)
		allEvents[i].EndRaw = FormatTime(allEvents[i].EndMS)
	}
	doc.Events = allEvents

	if kfBytes, err := os.ReadFile(filepath.Join(wd, "keyframes.txt")); err == nil {
		kfFPS := fps
		var kfMS []int64
		for _, rawLn := range strings.Split(strings.ReplaceAll(string(kfBytes), "\r\n", "\n"), "\n") {
			ln := strings.TrimSpace(rawLn)
			if ln == "" || strings.HasPrefix(ln, "#") {
				continue
			}
			if strings.HasPrefix(ln, "fps ") {
				if v, err := strconv.ParseFloat(strings.TrimSpace(ln[4:]), 64); err == nil && v > 0 {
					kfFPS = v
				}
			} else if fno, err := strconv.Atoi(ln); err == nil && fno >= 0 {
				kfMS = append(kfMS, int64(math.Round(float64(fno)*1000.0/math.Max(1.0, kfFPS))))
			}
		}
		if len(kfMS) > 0 {
			var dlgIndices []int
			for i, ev := range doc.Events {
				if ev.Style == "Dialogue" || ev.Style == "SourceSubAbove" || ev.Style == "SourceSubTop" {
					dlgIndices = append(dlgIndices, i)
				}
			}
			doc.SnapToKeyframes(kfMS, dlgIndices, 120)
		}
	}

	doc.SnapToFrames(fps)
	doc.SweepAndClampOverlaps(fps)

	overlaps := doc.CheckOverlaps(true, 0)
	if len(overlaps) > 0 {
		return BuildResult{}, fmt.Errorf("same-layer overlaps remain after build (%d)", len(overlaps))
	}
	val := doc.Validate()
	if val.ErrorCount > 0 {
		return BuildResult{}, fmt.Errorf("ASS validation reported %d error(s): %+v", val.ErrorCount, val.Issues)
	}

	rendered := doc.Render()
	if !strings.HasPrefix(rendered, "[Script Info]\n") {
		return BuildResult{}, fmt.Errorf("invalid ASS header at byte 0")
	}
	if err := domain.WriteBytesAtomic(outASS, []byte(rendered)); err != nil {
		return BuildResult{}, err
	}

	return BuildResult{
		OutASS:          outASS,
		Mode:            mode,
		SourceSub:       resolvedSrcSub,
		SourceSubEvents: len(layers[6]),
		TotalEvents:     len(doc.Events),
		Overlaps:        len(overlaps),
		Errors:          val.ErrorCount,
	}, nil
}
