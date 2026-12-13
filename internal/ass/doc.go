package ass

import (
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

const MaxTimeMS int64 = 35999990

type Style struct {
	Name            string
	Fontname        string
	Fontsize        string
	PrimaryColour   string
	SecondaryColour string
	OutlineColour   string
	BackColour      string
	Bold            string
	Italic          string
	Underline       string
	StrikeOut       string
	ScaleX          string
	ScaleY          string
	Spacing         string
	Angle           string
	BorderStyle     string
	Outline         string
	Shadow          string
	Alignment       string
	MarginL         string
	MarginR         string
	MarginV         string
	Encoding        string
}

type Event struct {
	IsComment bool
	Layer     int
	StartMS   int64
	EndMS     int64
	StartRaw  string
	EndRaw    string
	Style     string
	Name      string
	MarginL   int
	MarginR   int
	MarginV   int
	Effect    string
	Text      string
	Malformed bool
}

type Document struct {
	ScriptInfo     [][2]string
	HasScriptInfo  bool
	Styles         []Style
	StyleFormat    []string
	Events         []Event
	EventFormat    []string
	RawWarnings    []ValidationIssue
	UnknownSection []string
}

type OverlapPair struct {
	A         int   `json:"a"`
	B         int   `json:"b"`
	Layer     int   `json:"layer"`
	AStartMS  int64 `json:"a_start_ms"`
	AEndMS    int64 `json:"a_end_ms"`
	BStartMS  int64 `json:"b_start_ms"`
	BEndMS    int64 `json:"b_end_ms"`
	OverlapMS int64 `json:"overlap_ms"`
}

type ValidationIssue struct {
	Code     string `json:"code"`
	Severity string `json:"severity"`
	Kind     string `json:"kind"`
	Index    int    `json:"index"`
	Message  string `json:"message"`
}

type ValidationReport struct {
	ErrorCount   int               `json:"error_count"`
	WarningCount int               `json:"warning_count"`
	Issues       []ValidationIssue `json:"issues"`
}

// FormatTime writes Aegisub centisecond resolution (H:MM:SS.cc), rounding halves away from zero.
func FormatTime(ms int64) string {
	if ms < 0 {
		ms = 0
	}
	if ms > MaxTimeMS {
		ms = MaxTimeMS
	}
	totalCS := (ms + 5) / 10
	cs := totalCS % 100
	totalSec := totalCS / 100
	sec := totalSec % 60
	totalMin := totalSec / 60
	min := totalMin % 60
	hour := totalMin / 60
	return fmt.Sprintf("%d:%02d:%02d.%02d", hour, min, sec, cs)
}

func StoreMS(ms int64) int64 {
	if ms < 0 {
		return 0
	}
	if ms > MaxTimeMS {
		return MaxTimeMS
	}
	return ((ms + 5) / 10) * 10
}

func ParseTime(raw string) (int64, error) {
	s := strings.TrimSpace(raw)
	parts := strings.Split(s, ":")
	if len(parts) != 3 {
		return 0, fmt.Errorf("invalid timestamp %q", raw)
	}
	h, err := strconv.ParseInt(parts[0], 10, 64)
	if err != nil || h < 0 {
		return 0, fmt.Errorf("invalid hour in %q", raw)
	}
	m, err := strconv.ParseInt(parts[1], 10, 64)
	if err != nil || m < 0 || m >= 60 {
		return 0, fmt.Errorf("invalid minute in %q", raw)
	}
	secParts := strings.Split(parts[2], ".")
	if len(secParts) != 2 {
		return 0, fmt.Errorf("invalid seconds in %q", raw)
	}
	sec, err := strconv.ParseInt(secParts[0], 10, 64)
	if err != nil || sec < 0 || sec >= 60 {
		return 0, fmt.Errorf("invalid second in %q", raw)
	}
	csStr := secParts[1]
	for len(csStr) < 3 {
		csStr += "0"
	}
	msPart, err := strconv.ParseInt(csStr[:3], 10, 64)
	if err != nil || msPart < 0 {
		return 0, fmt.Errorf("invalid centisecond in %q", raw)
	}
	return ((h*3600 + m*60 + sec) * 1000) + msPart, nil
}

func NewDocument(title string) *Document {
	if strings.TrimSpace(title) == "" {
		title = "Broadcast ASS Fansub"
	}
	return &Document{
		HasScriptInfo: true,
		ScriptInfo: [][2]string{
			{"Title", title},
			{"ScriptType", "v4.00+"},
			{"WrapStyle", "2"},
			{"ScaledBorderAndShadow", "yes"},
			{"YCbCr Matrix", "TV.709"},
			{"PlayResX", "1920"},
			{"PlayResY", "1080"},
		},
		StyleFormat: []string{
			"Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour",
			"OutlineColour", "BackColour", "Bold", "Italic", "Underline", "StrikeOut",
			"ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle", "Outline", "Shadow",
			"Alignment", "MarginL", "MarginR", "MarginV", "Encoding",
		},
		Styles: []Style{
			{
				Name: "Default", Fontname: "Arial", Fontsize: "48",
				PrimaryColour: "&H00FFFFFF&", SecondaryColour: "&H000000FF&",
				OutlineColour: "&H00000000&", BackColour: "&H80000000&",
				Bold: "0", Italic: "0", Underline: "0", StrikeOut: "0",
				ScaleX: "100", ScaleY: "100", Spacing: "0", Angle: "0",
				BorderStyle: "1", Outline: "2", Shadow: "1", Alignment: "2",
				MarginL: "20", MarginR: "20", MarginV: "20", Encoding: "1",
			},
		},
		EventFormat: []string{
			"Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR", "MarginV", "Effect", "Text",
		},
	}
}

func Open(path string) (*Document, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(string(raw)), nil
}

func Parse(text string) *Document {
	text = strings.TrimPrefix(text, "\xef\xbb\xbf")
	doc := &Document{}
	section := ""
	for _, rawLn := range strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n") {
		ln := strings.TrimSpace(rawLn)
		if ln == "" || strings.HasPrefix(ln, ";") {
			continue
		}
		if strings.HasPrefix(ln, "[") && strings.HasSuffix(ln, "]") {
			section = strings.ToLower(ln)
			switch section {
			case "[script info]":
				doc.HasScriptInfo = true
			case "[v4+ styles]", "[v4 styles]", "[events]":
			default:
				doc.UnknownSection = append(doc.UnknownSection, ln)
			}
			continue
		}

		switch section {
		case "[script info]":
			if k, v, ok := strings.Cut(ln, ":"); ok {
				doc.ScriptInfo = append(doc.ScriptInfo, [2]string{strings.TrimSpace(k), strings.TrimSpace(v)})
			}
		case "[v4+ styles]", "[v4 styles]":
			if k, v, ok := strings.Cut(ln, ":"); ok {
				key := strings.ToLower(strings.TrimSpace(k))
				if key == "format" {
					for _, col := range strings.Split(v, ",") {
						doc.StyleFormat = append(doc.StyleFormat, strings.TrimSpace(col))
					}
				} else if key == "style" {
					parts := strings.Split(v, ",")
					for i := range parts {
						parts[i] = strings.TrimSpace(parts[i])
					}
					if len(parts) >= 23 {
						doc.Styles = append(doc.Styles, Style{
							Name: parts[0], Fontname: parts[1], Fontsize: parts[2],
							PrimaryColour: parts[3], SecondaryColour: parts[4],
							OutlineColour: parts[5], BackColour: parts[6],
							Bold: parts[7], Italic: parts[8], Underline: parts[9], StrikeOut: parts[10],
							ScaleX: parts[11], ScaleY: parts[12], Spacing: parts[13], Angle: parts[14],
							BorderStyle: parts[15], Outline: parts[16], Shadow: parts[17], Alignment: parts[18],
							MarginL: parts[19], MarginR: parts[20], MarginV: parts[21], Encoding: parts[22],
						})
					} else if len(parts) > 0 {
						doc.Styles = append(doc.Styles, Style{Name: parts[0]})
					}
				}
			}
		case "[events]":
			if k, v, ok := strings.Cut(ln, ":"); ok {
				key := strings.ToLower(strings.TrimSpace(k))
				if key == "format" {
					for _, col := range strings.Split(v, ",") {
						doc.EventFormat = append(doc.EventFormat, strings.TrimSpace(col))
					}
					continue
				}
				if key == "dialogue" || key == "comment" {
					fields := strings.SplitN(v, ",", 10)
					ev := Event{IsComment: key == "comment"}
					if len(fields) < 10 {
						ev.Malformed = true
					}
					if len(fields) > 0 {
						ev.Layer, _ = strconv.Atoi(strings.TrimSpace(fields[0]))
					}
					if len(fields) > 1 {
						ev.StartRaw = strings.TrimSpace(fields[1])
						if ms, err := ParseTime(ev.StartRaw); err == nil {
							ev.StartMS = ms
						}
					}
					if len(fields) > 2 {
						ev.EndRaw = strings.TrimSpace(fields[2])
						if ms, err := ParseTime(ev.EndRaw); err == nil {
							ev.EndMS = ms
						}
					}
					if len(fields) > 3 {
						ev.Style = strings.TrimSpace(fields[3])
					}
					if len(fields) > 4 {
						ev.Name = strings.TrimSpace(fields[4])
					}
					if len(fields) > 5 {
						ev.MarginL, _ = strconv.Atoi(strings.TrimSpace(fields[5]))
					}
					if len(fields) > 6 {
						ev.MarginR, _ = strconv.Atoi(strings.TrimSpace(fields[6]))
					}
					if len(fields) > 7 {
						ev.MarginV, _ = strconv.Atoi(strings.TrimSpace(fields[7]))
					}
					if len(fields) > 8 {
						ev.Effect = strings.TrimSpace(fields[8])
					}
					if len(fields) > 9 {
						ev.Text = fields[9]
					}
					doc.Events = append(doc.Events, ev)
				}
			}
		}
	}
	return doc
}

func (d *Document) WriteEventTimes(idx int, startMS, endMS int64) {
	s := StoreMS(startMS)
	e := StoreMS(endMS)
	d.Events[idx].StartMS = s
	d.Events[idx].EndMS = e
	d.Events[idx].StartRaw = FormatTime(s)
	d.Events[idx].EndRaw = FormatTime(e)
}

func (d *Document) SnapToKeyframes(keyframesMS []int64, indices []int, maxDistMS int64) {
	if len(keyframesMS) == 0 || len(indices) == 0 {
		return
	}
	seen := make(map[int64]struct{}, len(keyframesMS))
	kfs := make([]int64, 0, len(keyframesMS))
	for _, k := range keyframesMS {
		if _, ok := seen[k]; !ok {
			seen[k] = struct{}{}
			kfs = append(kfs, k)
		}
	}
	sort.Slice(kfs, func(i, j int) bool { return kfs[i] < kfs[j] })

	nearest := func(old int64) int64 {
		i := sort.Search(len(kfs), func(idx int) bool { return kfs[idx] >= old })
		best := kfs[0]
		bestDist := int64(math.MaxInt64)
		for _, candIdx := range []int{i - 1, i} {
			if candIdx < 0 || candIdx >= len(kfs) {
				continue
			}
			k := kfs[candIdx]
			dist := old - k
			if dist < 0 {
				dist = -dist
			}
			if dist < bestDist || (dist == bestDist && k < best) {
				bestDist = dist
				best = k
			}
		}
		if maxDistMS >= 0 && bestDist > maxDistMS {
			return old
		}
		return best
	}

	for _, idx := range indices {
		ev := d.Events[idx]
		ns := nearest(ev.StartMS)
		ne := nearest(ev.EndMS)
		if ne < ns {
			ne = ns
		}
		if ns != ev.StartMS || ne != ev.EndMS {
			d.WriteEventTimes(idx, ns, ne)
		}
	}
}

func (d *Document) SnapToFrames(fps float64) {
	if fps <= 0 {
		return
	}
	snapOne := func(ms int64) int64 {
		frame := int(math.Round((float64(ms) / 1000.0) * fps))
		return int64(math.Round((float64(frame) / fps) * 1000.0))
	}
	for i := range d.Events {
		ev := d.Events[i]
		ns := snapOne(ev.StartMS)
		ne := snapOne(ev.EndMS)
		if ne < ns {
			ne = ns
		}
		if ns != ev.StartMS || ne != ev.EndMS {
			d.WriteEventTimes(i, ns, ne)
		}
	}
}

func (d *Document) SweepAndClampOverlaps(fps float64) {
	frameMS := max(int64(20), int64(math.Round(1000.0/math.Max(1.0, fps))))
	byLayer := make(map[int][]int)
	for i := range d.Events {
		if d.Events[i].EndMS <= d.Events[i].StartMS+90 {
			d.WriteEventTimes(i, d.Events[i].StartMS, d.Events[i].StartMS+200)
		}
		byLayer[d.Events[i].Layer] = append(byLayer[d.Events[i].Layer], i)
	}
	for _, group := range byLayer {
		sort.SliceStable(group, func(a, b int) bool {
			ea, eb := d.Events[group[a]], d.Events[group[b]]
			if ea.StartMS != eb.StartMS {
				return ea.StartMS < eb.StartMS
			}
			return ea.EndMS < eb.EndMS
		})
		for j := 0; j < len(group)-1; j++ {
			ci, ni := group[j], group[j+1]
			cur := &d.Events[ci]
			nxt := &d.Events[ni]
			if cur.EndMS > nxt.StartMS {
				if nxt.StartMS >= cur.StartMS+frameMS {
					d.WriteEventTimes(ci, cur.StartMS, nxt.StartMS)
				} else {
					newStart := cur.StartMS + frameMS
					d.WriteEventTimes(ci, cur.StartMS, newStart)
					nxtEnd := nxt.EndMS
					if nxtEnd < newStart+frameMS {
						nxtEnd = newStart + frameMS
					}
					d.WriteEventTimes(ni, newStart, nxtEnd)
				}
			}
		}
	}
}

func (d *Document) CheckOverlaps(layerStrict bool, tolerateMS int64) []OverlapPair {
	type indexedEv struct {
		idx int
		ev  Event
	}
	groups := make(map[int][]indexedEv)
	for i, ev := range d.Events {
		if ev.IsComment {
			continue
		}
		key := 0
		if layerStrict {
			key = ev.Layer
		}
		groups[key] = append(groups[key], indexedEv{idx: i, ev: ev})
	}
	var pairs []OverlapPair
	layers := make([]int, 0, len(groups))
	for l := range groups {
		layers = append(layers, l)
	}
	sort.Ints(layers)
	for _, l := range layers {
		grp := groups[l]
		sort.SliceStable(grp, func(i, j int) bool {
			if grp[i].ev.StartMS != grp[j].ev.StartMS {
				return grp[i].ev.StartMS < grp[j].ev.StartMS
			}
			return grp[i].ev.EndMS < grp[j].ev.EndMS
		})
		for i := 0; i < len(grp); i++ {
			a := grp[i]
			for j := i + 1; j < len(grp); j++ {
				b := grp[j]
				if b.ev.StartMS >= a.ev.EndMS {
					break
				}
				ovStart := max(a.ev.StartMS, b.ev.StartMS)
				ovEnd := min(a.ev.EndMS, b.ev.EndMS)
				ov := ovEnd - ovStart
				if ov > tolerateMS {
					pairs = append(pairs, OverlapPair{
						A: a.idx, B: b.idx, Layer: l,
						AStartMS: a.ev.StartMS, AEndMS: a.ev.EndMS,
						BStartMS: b.ev.StartMS, BEndMS: b.ev.EndMS,
						OverlapMS: ov,
					})
				}
			}
		}
	}
	return pairs
}

func (d *Document) Validate() ValidationReport {
	var rep ValidationReport
	add := func(code, sev, kind string, idx int, msg string) {
		rep.Issues = append(rep.Issues, ValidationIssue{
			Code: code, Severity: sev, Kind: kind, Index: idx, Message: msg,
		})
		if sev == "error" {
			rep.ErrorCount++
		} else {
			rep.WarningCount++
		}
	}

	seenInfo := make(map[string]int)
	for i, kv := range d.ScriptInfo {
		nk := strings.ToLower(strings.TrimSpace(kv[0]))
		if prev, ok := seenInfo[nk]; ok {
			add("duplicate_script_info_key", "warning", "script_info", i, fmt.Sprintf("duplicate key %q (prev %d)", kv[0], prev))
		} else {
			seenInfo[nk] = i
		}
	}
	if !d.HasScriptInfo {
		add("missing_script_type", "warning", "document", 0, "document has no [Script Info] section")
	} else if _, ok := seenInfo["scripttype"]; !ok {
		add("missing_script_type", "warning", "document", 0, "missing ScriptType")
	}

	byStyle := make(map[string][]int)
	for i, st := range d.Styles {
		k := strings.ToLower(strings.TrimSpace(st.Name))
		if k == "" {
			add("malformed_line", "warning", "style", i, "style has empty Name")
		}
		byStyle[k] = append(byStyle[k], i)
	}
	for k, idxs := range byStyle {
		if k != "" && len(idxs) > 1 {
			add("duplicate_style_name", "error", "style", idxs[1], fmt.Sprintf("duplicate style %q", k))
		}
	}

	for _, s := range d.UnknownSection {
		add("unknown_section", "warning", "section", 0, fmt.Sprintf("unknown section %s", s))
	}

	dlgUse := make(map[string]int)
	cmtUse := make(map[string]int)
	for i, ev := range d.Events {
		sk := strings.ToLower(strings.TrimSpace(ev.Style))
		if sk == "" {
			add("missing_style", "error", "line", i, "empty Style")
		} else if _, ok := byStyle[sk]; !ok {
			add("missing_style", "error", "line", i, fmt.Sprintf("undefined style %q", ev.Style))
		}
		if ev.IsComment {
			cmtUse[sk]++
		} else {
			dlgUse[sk]++
		}
		if ev.Malformed {
			add("field_count_mismatch", "error", "line", i, "event field count < 10")
		}
		st, errS := ParseTime(ev.StartRaw)
		en, errE := ParseTime(ev.EndRaw)
		if errS != nil {
			add("invalid_timestamp", "error", "line", i, errS.Error())
		}
		if errE != nil {
			add("invalid_timestamp", "error", "line", i, errE.Error())
		}
		if errS == nil && errE == nil {
			if en < st {
				add("end_before_start", "error", "line", i, fmt.Sprintf("end %s < start %s", ev.EndRaw, ev.StartRaw))
			} else if en == st {
				add("zero_duration", "warning", "line", i, "zero duration")
			}
		}
	}
	for i, st := range d.Styles {
		k := strings.ToLower(st.Name)
		if dlgUse[k] == 0 && cmtUse[k] > 0 {
			add("comments_only_style", "warning", "style", i, fmt.Sprintf("style %q only used by comments", st.Name))
		}
	}
	return rep
}

func (d *Document) Render() string {
	var b strings.Builder
	b.WriteString("[Script Info]\n")
	for _, kv := range d.ScriptInfo {
		b.WriteString(kv[0])
		b.WriteString(": ")
		b.WriteString(kv[1])
		b.WriteByte('\n')
	}
	b.WriteString("[V4+ Styles]\nFormat: ")
	b.WriteString(strings.Join(d.StyleFormat, ", "))
	b.WriteByte('\n')
	for _, st := range d.Styles {
		if st.Name == "Default" {
			b.WriteString("Style:Default,")
		} else {
			b.WriteString("Style: ")
			b.WriteString(st.Name)
			b.WriteByte(',')
		}
		cols := []string{
			st.Fontname, st.Fontsize, st.PrimaryColour, st.SecondaryColour,
			st.OutlineColour, st.BackColour, st.Bold, st.Italic, st.Underline, st.StrikeOut,
			st.ScaleX, st.ScaleY, st.Spacing, st.Angle, st.BorderStyle, st.Outline, st.Shadow,
			st.Alignment, st.MarginL, st.MarginR, st.MarginV, st.Encoding,
		}
		b.WriteString(strings.Join(cols, ","))
		b.WriteByte('\n')
	}
	b.WriteString("[Events]\nFormat: ")
	b.WriteString(strings.Join(d.EventFormat, ", "))
	b.WriteByte('\n')
	for _, ev := range d.Events {
		kind := "Dialogue"
		if ev.IsComment {
			kind = "Comment"
		}
		startStr := ev.StartRaw
		if startStr == "" {
			startStr = FormatTime(ev.StartMS)
		}
		endStr := ev.EndRaw
		if endStr == "" {
			endStr = FormatTime(ev.EndMS)
		}
		fmt.Fprintf(&b, "%s: %d,%s,%s,%s,%s,%d,%d,%d,%s,%s\n",
			kind, ev.Layer, startStr, endStr, ev.Style, ev.Name,
			ev.MarginL, ev.MarginR, ev.MarginV, ev.Effect, ev.Text,
		)
	}
	return b.String()
}
