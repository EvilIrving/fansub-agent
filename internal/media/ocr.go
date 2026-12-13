package media

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

type BandSpec struct {
	Name      string  `json:"name" yaml:"name"`
	Crop      []int   `json:"crop" yaml:"crop"`
	Engine    string  `json:"engine" yaml:"engine"`
	Langs     string  `json:"langs" yaml:"langs"`
	RapidLang string  `json:"rapid_lang" yaml:"rapid_lang"`
	MinGlyphH float64 `json:"min_glyph_h" yaml:"min_glyph_h"`
	Role      string  `json:"role" yaml:"role"`
	MidMask   bool    `json:"mid_mask" yaml:"mid_mask"`
}

type BandsFile struct {
	Bands []BandSpec `json:"bands" yaml:"bands"`
}

type OCRLineOut struct {
	Text string    `json:"text"`
	Conf float64   `json:"conf"`
	Box  []float64 `json:"box"`
}

type OCRCueOut struct {
	Idx      int          `json:"idx"`
	Band     string       `json:"band"`
	Role     string       `json:"role"`
	Start    float64      `json:"start"`
	End      float64      `json:"end"`
	MidFrame int          `json:"mid_frame"`
	Lines    []OCRLineOut `json:"lines"`
	FullText string       `json:"full_text"`
}

func LoadBandsConfig(configPath string) (BandsFile, error) {
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return BandsFile{}, err
	}
	var bf BandsFile
	ext := strings.ToLower(filepath.Ext(configPath))
	if ext == ".yaml" || ext == ".yml" {
		if err := yaml.Unmarshal(raw, &bf); err != nil {
			return BandsFile{}, err
		}
		return bf, nil
	}
	if err := json.Unmarshal(raw, &bf); err != nil {
		return BandsFile{}, err
	}
	return bf, nil
}

func TopLeftBoxToVSFFractions(box []int, width, height int) map[string]float64 {
	x1 := math.Max(0, math.Min(float64(width), float64(box[0])))
	x2 := math.Max(x1+4, math.Min(float64(width), float64(box[2])))
	y1 := math.Max(0, math.Min(float64(height), float64(box[1])))
	y2 := math.Max(y1+4, math.Min(float64(height), float64(box[3])))
	r5 := func(v float64) float64 { return math.Round(v*1e5) / 1e5 }
	return map[string]float64{
		"le": r5(x1 / float64(width)),
		"re": r5(x2 / float64(width)),
		"te": r5(1.0 - y1/float64(height)),
		"be": r5(1.0 - y2/float64(height)),
	}
}

func unionOCRBox(lines []OCRLineOut) []float64 {
	var valid []OCRLineOut
	for _, l := range lines {
		if len(l.Box) >= 4 {
			valid = append(valid, l)
		}
	}
	if len(valid) == 0 {
		return nil
	}
	bx := []float64{valid[0].Box[0], valid[0].Box[1], valid[0].Box[2], valid[0].Box[3]}
	for _, l := range valid[1:] {
		if l.Box[0] < bx[0] {
			bx[0] = l.Box[0]
		}
		if l.Box[1] < bx[1] {
			bx[1] = l.Box[1]
		}
		if l.Box[2] > bx[2] {
			bx[2] = l.Box[2]
		}
		if l.Box[3] > bx[3] {
			bx[3] = l.Box[3]
		}
	}
	return bx
}

func RunOCRBands(workdir, configPath string, workers int, force bool) (map[string]string, error) {
	if workers <= 0 {
		workers = 6
	}
	wd := workdir
	var meta domain.Meta
	mb, err := os.ReadFile(filepath.Join(wd, "meta.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(mb, &meta); err != nil {
		return nil, err
	}
	bf, err := LoadBandsConfig(configPath)
	if err != nil {
		return nil, err
	}
	if len(bf.Bands) == 0 {
		return nil, fmt.Errorf("no bands configured in %s", configPath)
	}

	origVideo := meta.Path
	proxyVideo := origVideo
	if fileExists(filepath.Join(wd, "proxy_540p.mp4")) {
		proxyVideo = filepath.Join(wd, "proxy_540p.mp4")
	}
	fps := meta.FPS
	if fps <= 0 {
		fps = 29.97
	}
	w, h := meta.Width, meta.Height
	if w <= 0 {
		w = 1920
	}
	if h <= 0 {
		h = 1080
	}

	vsfBin := config.ResolveBin("videosubfinder")
	ffmpegBin := config.ResolveBin("ffmpeg")
	results := make(map[string]string)
	var subcovers []domain.SubCover

	for _, b := range bf.Bands {
		if len(b.Crop) < 4 {
			continue
		}
		bname := b.Name
		role := b.Role
		if role == "" {
			role = "card"
		}
		engine := b.Engine
		if engine == "" {
			engine = "vision"
		}
		langs := b.Langs
		if langs == "" {
			langs = "ko-KR,en-US"
		}
		frac := TopLeftBoxToVSFFractions(b.Crop, w, h)
		vsfWork := filepath.Join(wd, "vsf_work_"+bname)
		vsfSRT := filepath.Join(wd, "vsf_"+bname+".srt")
		if force || !fileExists(vsfSRT) {
			if vsfBin == "" {
				return nil, fmt.Errorf("videosubfinder not found on PATH")
			}
			_ = os.MkdirAll(vsfWork, 0o755)
			out, err := exec.Command(vsfBin, "-c", "-r", "-i", proxyVideo, "-o", vsfWork, "-dsi", "-ces", vsfSRT,
				"-te", fmt.Sprintf("%.5f", frac["te"]),
				"-be", fmt.Sprintf("%.5f", frac["be"]),
				"-le", fmt.Sprintf("%.5f", frac["le"]),
				"-re", fmt.Sprintf("%.5f", frac["re"]),
			).CombinedOutput()
			if err != nil {
				return nil, fmt.Errorf("videosubfinder band %s failed: %w (%s)", bname, err, strings.TrimSpace(string(out)))
			}
		}
		rawCues, err := ParseSRTCues(vsfSRT)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", vsfSRT, err)
		}

		cropDir := filepath.Join(wd, "crops_"+bname)
		_ = os.MkdirAll(cropDir, 0o755)
		type cropTask struct {
			idx      int
			start    float64
			end      float64
			midFrame int
			midSec   float64
			outPath  string
		}
		var tasks []cropTask
		for i, rc := range rawCues {
			midSec := 0.5 * (rc.Start + rc.End)
			mf := int(math.Round(midSec * fps))
			tasks = append(tasks, cropTask{
				idx: i, start: rc.Start, end: rc.End, midFrame: mf, midSec: midSec,
				outPath: filepath.Join(cropDir, fmt.Sprintf("c_%04d.jpg", i)),
			})
		}

		var pending []cropTask
		for _, tk := range tasks {
			if force || !fileExists(tk.outPath) {
				pending = append(pending, tk)
			}
		}
		if len(pending) > 0 {
			if ffmpegBin == "" {
				return nil, fmt.Errorf("ffmpeg not found on PATH for crop extraction")
			}
			cw := max(4, b.Crop[2]-b.Crop[0])
			ch := max(4, b.Crop[3]-b.Crop[1])
			cropFilter := fmt.Sprintf("crop=%d:%d:%d:%d", cw, ch, b.Crop[0], b.Crop[1])
			sem := make(chan struct{}, workers)
			errCh := make(chan error, len(pending))
			var wg sync.WaitGroup
			for _, tk := range pending {
				wg.Add(1)
				go func(item cropTask) {
					defer wg.Done()
					sem <- struct{}{}
					defer func() { <-sem }()
					if out, err := exec.Command(ffmpegBin, "-y", "-v", "error", "-ss", fmt.Sprintf("%.3f", item.midSec),
						"-i", origVideo, "-vf", cropFilter, "-frames:v", "1", "-q:v", "2", item.outPath).CombinedOutput(); err != nil {
						errCh <- fmt.Errorf("ffmpeg crop %s: %w (%s)", item.outPath, err, strings.TrimSpace(string(out)))
					}
				}(tk)
			}
			wg.Wait()
			close(errCh)
			if cErr := <-errCh; cErr != nil {
				return nil, cErr
			}
		}

		var validItems []cropTask
		var listLines []string
		for _, tk := range tasks {
			if fileExists(tk.outPath) {
				validItems = append(validItems, tk)
				listLines = append(listLines, tk.outPath)
			}
		}
		listFile := filepath.Join(wd, "list_"+bname+".txt")
		listBody := ""
		if len(listLines) > 0 {
			listBody = strings.Join(listLines, "\n") + "\n"
		}
		if err := domain.WriteBytesAtomic(listFile, []byte(listBody)); err != nil {
			return nil, err
		}

		rawJSONL := filepath.Join(wd, "raw_ocr_"+bname+".jsonl")
		if len(validItems) > 0 && (force || !fileExists(rawJSONL)) {
			if engine == "rapidocr" {
				ocrBin := config.ResolveBin("ocr")
				if ocrBin == "" {
					return nil, fmt.Errorf("ocr binary not found on PATH for rapidocr band %s", bname)
				}
				args := []string{"--json", "--list", listFile, "--out", rawJSONL}
				if b.RapidLang != "" {
					args = append(args, "--lang", b.RapidLang)
				}
				if out, err := exec.Command(ocrBin, args...).CombinedOutput(); err != nil {
					return nil, fmt.Errorf("ocr band %s failed: %w (%s)", bname, err, strings.TrimSpace(string(out)))
				}
			} else {
				visBin := config.ResolveBin("vision-ocr")
				if visBin == "" {
					return nil, fmt.Errorf("vision-ocr binary not found on PATH for vision band %s", bname)
				}
				if out, err := exec.Command(visBin, "--langs", langs, "--list", listFile, "--out", rawJSONL).CombinedOutput(); err != nil {
					return nil, fmt.Errorf("vision-ocr band %s failed: %w (%s)", bname, err, strings.TrimSpace(string(out)))
				}
			}
		}

		type rawLine struct {
			Text       string    `json:"text"`
			Confidence *float64  `json:"confidence"`
			Score      *float64  `json:"score"`
			Box        []float64 `json:"box"`
		}
		type rawRec struct {
			File  string    `json:"file"`
			Lines []rawLine `json:"lines"`
		}
		ocrByFile := make(map[string]rawRec)
		if fileExists(rawJSONL) {
			if rb, err := os.ReadFile(rawJSONL); err == nil {
				for _, ln := range strings.Split(strings.TrimSpace(string(rb)), "\n") {
					ln = strings.TrimSpace(ln)
					if ln == "" {
						continue
					}
					var rec rawRec
					if json.Unmarshal([]byte(ln), &rec) == nil && rec.Lines != nil {
						ocrByFile[rec.File] = rec
					}
				}
			}
		}

		var outCues []OCRCueOut
		for _, tk := range validItems {
			rec := ocrByFile[tk.outPath]
			var glines []OCRLineOut
			for _, rl := range rec.Lines {
				txt := strings.TrimSpace(rl.Text)
				if txt == "" || len(rl.Box) < 4 {
					continue
				}
				gh := rl.Box[3] - rl.Box[1]
				if b.MinGlyphH > 0 && gh < b.MinGlyphH {
					continue
				}
				conf := 1.0
				if rl.Confidence != nil {
					conf = *rl.Confidence
				} else if rl.Score != nil {
					conf = *rl.Score
				}
				glines = append(glines, OCRLineOut{
					Text: txt,
					Conf: math.Round(conf*1000) / 1000,
					Box: []float64{
						math.Round((rl.Box[0]+float64(b.Crop[0]))*10) / 10,
						math.Round((rl.Box[1]+float64(b.Crop[1]))*10) / 10,
						math.Round((rl.Box[2]+float64(b.Crop[0]))*10) / 10,
						math.Round((rl.Box[3]+float64(b.Crop[1]))*10) / 10,
					},
				})
			}
			var texts []string
			for _, gl := range glines {
				texts = append(texts, gl.Text)
			}
			fullText := strings.Join(texts, " / ")
			outCues = append(outCues, OCRCueOut{
				Idx:      tk.idx,
				Band:     bname,
				Role:     role,
				Start:    tk.start,
				End:      tk.end,
				MidFrame: tk.midFrame,
				Lines:    glines,
				FullText: fullText,
			})
			if role == "subcover" && len(glines) > 0 {
				if bx := unionOCRBox(glines); len(bx) >= 4 {
					subcovers = append(subcovers, domain.SubCover{
						Start:   tk.start,
						End:     tk.end,
						X1:      int(math.Round(bx[0] - 26)),
						Y1:      int(math.Round(bx[1] - 4)),
						X2:      int(math.Round(bx[2] + 26)),
						Y2:      int(math.Round(bx[3] + 8)),
						MidMask: b.MidMask,
						MtZh:    fullText,
					})
				}
			}
		}

		outFile := filepath.Join(wd, "ocr_"+bname+".json")
		if err := domain.WriteJSONAtomic(outFile, outCues); err != nil {
			return nil, err
		}
		results[bname] = outFile
	}

	if len(subcovers) > 0 {
		if err := domain.WriteJSONAtomic(filepath.Join(wd, "subcovers.json"), subcovers); err != nil {
			return nil, err
		}
	}
	return results, nil
}
