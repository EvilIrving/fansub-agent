package media

import (
	"encoding/json"
	"fmt"
	"image"
	"image/draw"
	"image/jpeg"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/EvilIrving/fansub-agent/internal/ass"
	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

var reBadgePrefix = regexp.MustCompile(`^\s*\[?([^|\]:：/]{1,16})\]?\s*[|｜:：]\s*(.+)$`)

type UnresolvedShot struct {
	ShotID int     `json:"shot_id"`
	Start  float64 `json:"start"`
	End    float64 `json:"end"`
	CueIDs []int   `json:"cue_ids"`
}

type SheetCell struct {
	Cell   int     `json:"cell"`
	ShotID int     `json:"shot_id"`
	MidSec float64 `json:"mid_sec"`
	CueIDs []int   `json:"cue_ids"`
}

type SheetInfo struct {
	Sheet string      `json:"sheet"`
	Cells []SheetCell `json:"cells"`
}

type FuseResult struct {
	DialogueCues     int `json:"dialogue_cues"`
	SpeakerLocked    int `json:"speaker_locked"`
	UnresolvedShots  int `json:"unresolved_shots"`
	ContactSheets    int `json:"contact_sheets"`
	GraphicsScreens  int `json:"graphics_screens"`
	HasVoiceprints   bool `json:"has_voiceprints"`
}

func RenderUnresolvedContactSheets(videoPath string, unresolved []UnresolvedShot, outdir string, cols, rows int) ([]SheetInfo, error) {
	if cols <= 0 {
		cols = 4
	}
	if rows <= 0 {
		rows = 5
	}
	if len(unresolved) == 0 {
		return nil, nil
	}
	ffmpeg := config.ResolveBin("ffmpeg")
	if ffmpeg == "" || !fileExists(videoPath) {
		return nil, nil
	}
	if err := os.MkdirAll(outdir, 0o755); err != nil {
		return nil, err
	}

	tmpDir, err := os.MkdirTemp("", "fansub_sheets_")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmpDir)

	const cellW, cellH = 480, 270
	perSheet := cols * rows
	var sheets []SheetInfo

	for sIdx := 0; sIdx*perSheet < len(unresolved); sIdx++ {
		off := sIdx * perSheet
		chunk := unresolved[off:min(len(unresolved), off+perSheet)]
		canvas := image.NewRGBA(image.Rect(0, 0, cols*cellW, rows*cellH))
		draw.Draw(canvas, canvas.Bounds(), &image.Uniform{C: image.Black.C}, image.Point{}, draw.Src)

		var cells []SheetCell
		for cIdx, sh := range chunk {
			midT := 0.5 * (sh.Start + sh.End)
			thumbPath := filepath.Join(tmpDir, fmt.Sprintf("t_%d_%d.jpg", sIdx, cIdx))
			_ = exec.Command(ffmpeg, "-y", "-v", "error", "-ss", fmt.Sprintf("%.3f", midT),
				"-i", videoPath, "-vf", fmt.Sprintf("scale=%d:%d", cellW, cellH), "-frames:v", "1", "-q:v", "3", thumbPath).Run()
			row, col := cIdx/cols, cIdx%cols
			dstRect := image.Rect(col*cellW, row*cellH, (col+1)*cellW, (row+1)*cellH)
			if f, err := os.Open(thumbPath); err == nil {
				if img, err := jpeg.Decode(f); err == nil {
					draw.Draw(canvas, dstRect, img, img.Bounds().Min, draw.Src)
				}
				_ = f.Close()
			}
			firstCue := -1
			if len(sh.CueIDs) > 0 {
				firstCue = sh.CueIDs[0]
			}
			ass.DrawBadgeLabel(
				canvas,
				image.Rect(dstRect.Min.X, dstRect.Min.Y, min(dstRect.Max.X, dstRect.Min.X+265), dstRect.Min.Y+30),
				fmt.Sprintf("S:%d @%.1fs C#%d", sh.ShotID, midT, firstCue),
				2,
			)
			cells = append(cells, SheetCell{
				Cell:   cIdx,
				ShotID: sh.ShotID,
				MidSec: math.Round(midT*100) / 100,
				CueIDs: sh.CueIDs,
			})
		}

		sheetPath := filepath.Join(outdir, fmt.Sprintf("sheet_%02d.jpg", sIdx))
		f, err := os.Create(sheetPath)
		if err != nil {
			return nil, err
		}
		encErr := jpeg.Encode(f, canvas, &jpeg.Options{Quality: 88})
		_ = f.Close()
		if encErr != nil {
			return nil, encErr
		}
		sheets = append(sheets, SheetInfo{Sheet: sheetPath, Cells: cells})
	}
	return sheets, nil
}

func RunFuse(workdir, glossaryPath string, skipSheets bool) (FuseResult, error) {
	wd := workdir
	var meta domain.Meta
	mb, err := os.ReadFile(filepath.Join(wd, "meta.json"))
	if err != nil {
		return FuseResult{}, err
	}
	if err := json.Unmarshal(mb, &meta); err != nil {
		return FuseResult{}, err
	}

	var shots []domain.Shot
	sb, err := os.ReadFile(filepath.Join(wd, "shots.json"))
	if err != nil {
		return FuseResult{}, err
	}
	if err := json.Unmarshal(sb, &shots); err != nil {
		return FuseResult{}, err
	}

	var asrCues []domain.ASRCue
	ab, err := os.ReadFile(filepath.Join(wd, "asr_cues.json"))
	if err != nil {
		return FuseResult{}, err
	}
	if err := json.Unmarshal(ab, &asrCues); err != nil {
		return FuseResult{}, err
	}

	g, err := domain.LoadGlossary(glossaryPath)
	if err != nil {
		return FuseResult{}, err
	}

	aliasToZh := make(map[string]string)
	for _, c := range g.Cast {
		aliasToZh[strings.ToLower(c.Zh)] = c.Zh
		for _, k := range []string{c.Source, c.Ko, c.En} {
			if tk := strings.TrimSpace(k); tk != "" {
				aliasToZh[strings.ToLower(tk)] = c.Zh
			}
		}
		for _, al := range c.Aliases {
			if tal := strings.TrimSpace(al); tal != "" {
				aliasToZh[strings.ToLower(tal)] = c.Zh
			}
		}
	}

	var cues []domain.DialogueUnifiedCue
	for _, ac := range asrCues {
		mid := 0.5 * (ac.Start + ac.End)
		shID := 0
		for _, s := range shots {
			if mid >= s.Start && mid <= s.End {
				shID = s.ShotID
				break
			}
		}
		cues = append(cues, domain.DialogueUnifiedCue{
			ID:        ac.ID,
			Start:     ac.Start,
			End:       ac.End,
			Text:      ac.Text,
			WordCount: ac.WordCount,
			ShotID:    shID,
		})
	}

	ocrFiles, _ := filepath.Glob(filepath.Join(wd, "ocr_*.json"))
	sort.Strings(ocrFiles)
	var sourceSubs []OCRCueOut
	var screens []domain.ScreenItem
	for _, f := range ocrFiles {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		var rows []OCRCueOut
		if json.Unmarshal(raw, &rows) != nil {
			continue
		}
		for _, it := range rows {
			if len(it.Lines) == 0 {
				continue
			}
			switch it.Role {
			case "subcover":
				continue
			case "source_sub":
				sourceSubs = append(sourceSubs, it)
			default:
				if bx := unionOCRBox(it.Lines); len(bx) >= 4 {
					screens = append(screens, domain.ScreenItem{
						Band:   it.Band,
						Start:  it.Start,
						End:    it.End,
						Source: it.FullText,
						Box:    bx,
					})
				}
			}
		}
	}

	var cleanSourceSubs []OCRCueOut
	for _, ss := range sourceSubs {
		dur := ss.End - ss.Start
		ovCues := 0
		for _, a := range asrCues {
			if min(ss.End, a.End)-max(ss.Start, a.Start) >= 0.35 {
				ovCues++
			}
		}
		if dur >= 6.5 && ovCues >= 2 && len(ss.Lines) > 0 {
			if bx := unionOCRBox(ss.Lines); len(bx) >= 4 {
				screens = append(screens, domain.ScreenItem{
					Band:   "editorial_banner",
					Start:  ss.Start,
					End:    ss.End,
					Source: ss.FullText,
					Box:    bx,
				})
			}
		} else {
			cleanSourceSubs = append(cleanSourceSubs, ss)
		}
	}

	for i := range cues {
		c := &cues[i]
		for _, ss := range cleanSourceSubs {
			if min(ss.End, c.End)-max(ss.Start, c.Start) >= 0.25 {
				if m := reBadgePrefix.FindStringSubmatch(ss.FullText); len(m) >= 2 {
					canon := aliasToZh[strings.ToLower(strings.TrimSpace(m[1]))]
					if canon != "" {
						c.SpeakerZh = canon
						c.SpeakerSource = "source_badge"
						break
					}
				}
			}
		}
	}

	shotCues := make(map[int][]int)
	for i := range cues {
		shotCues[cues[i].ShotID] = append(shotCues[cues[i].ShotID], i)
	}
	for _, idxs := range shotCues {
		locked := make(map[string]struct{})
		for _, ci := range idxs {
			sp := cues[ci].SpeakerZh
			if sp != "" && !strings.Contains(sp, "/") {
				locked[sp] = struct{}{}
			}
		}
		if len(locked) == 1 {
			var only string
			for k := range locked {
				only = k
			}
			for _, ci := range idxs {
				if cues[ci].SpeakerZh == "" {
					cues[ci].SpeakerZh = only
					cues[ci].SpeakerSource = "shot_propagation"
				}
			}
		}
	}

	shotMap := make(map[int]domain.Shot, len(shots))
	for _, s := range shots {
		shotMap[s.ShotID] = s
	}
	var shotIDs []int
	for sid := range shotCues {
		shotIDs = append(shotIDs, sid)
	}
	sort.Ints(shotIDs)

	var unresolved []UnresolvedShot
	for _, sid := range shotIDs {
		idxs := shotCues[sid]
		hasEmpty := false
		var cueIDs []int
		for _, ci := range idxs {
			cueIDs = append(cueIDs, cues[ci].ID)
			if cues[ci].SpeakerZh == "" {
				hasEmpty = true
			}
		}
		if hasEmpty {
			sh := shotMap[sid]
			st, en := sh.Start, sh.End
			if en <= st && len(idxs) > 0 {
				st = cues[idxs[0]].Start
				en = cues[idxs[len(idxs)-1]].End
			}
			unresolved = append(unresolved, UnresolvedShot{ShotID: sid, Start: st, End: en, CueIDs: cueIDs})
		}
	}

	var sheets []SheetInfo
	if !skipSheets && os.Getenv("FANSUB_SKIP_SHEETS") != "1" && len(unresolved) > 0 {
		var err error
		sheets, err = RenderUnresolvedContactSheets(meta.Path, unresolved, filepath.Join(wd, "shot_sheets"), 4, 5)
		if err != nil {
			return FuseResult{}, err
		}
	}

	if err := domain.WriteJSONAtomic(filepath.Join(wd, "dialogue_unified.json"), cues); err != nil {
		return FuseResult{}, err
	}
	if err := domain.WriteJSONAtomic(filepath.Join(wd, "graphics_unified.json"), domain.GraphicsDoc{
		Screens:   screens,
		Houses:    []domain.SpanItem{},
		Questions: []domain.SpanItem{},
	}); err != nil {
		return FuseResult{}, err
	}
	if err := domain.WriteJSONAtomic(filepath.Join(wd, "unresolved_sheets.json"), sheets); err != nil {
		return FuseResult{}, err
	}

	lockedCount := 0
	for _, c := range cues {
		if c.SpeakerZh != "" {
			lockedCount++
		}
	}
	return FuseResult{
		DialogueCues:    len(cues),
		SpeakerLocked:   lockedCount,
		UnresolvedShots: len(unresolved),
		ContactSheets:   len(sheets),
		GraphicsScreens: len(screens),
		HasVoiceprints:  false,
	}, nil
}
