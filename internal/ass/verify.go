package ass

import (
	"bytes"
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

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

var (
	reASSTag        = regexp.MustCompile(`\{[^}]*\}`)
	reSpeakerTag    = regexp.MustCompile(`【([^】]+)】`)
	reHangul        = regexp.MustCompile(`[\x{ac00}-\x{d7a3}\x{3131}-\x{318e}]`)
	sourceSubStyles = map[string]bool{"SourceSub": true, "SourceSubAbove": true, "SourceSubTop": true}
	dialogueStyles  = map[string]bool{"Dialogue": true, "Default": true, "Host": true, "Whisper": true}
)

type VerifyReport struct {
	Passed            bool     `json:"passed"`
	ASSFile           string   `json:"ass_file"`
	Video             string   `json:"video"`
	TotalEvents       int      `json:"total_events"`
	DialogueEvents    int      `json:"dialogue_events"`
	SourceSubEvents   int      `json:"source_sub_events"`
	SpeakerTagged     string   `json:"speaker_tagged"`
	UniqueSpeakers    []string `json:"unique_speakers"`
	SameLayerOverlaps int      `json:"same_layer_overlaps"`
	ValidateErrors    int      `json:"validate_errors"`
	ValidateWarnings  int      `json:"validate_warnings"`
	HangulLeaks       int      `json:"hangul_leaks"`
	SEConvInfoOK      bool     `json:"seconv_info_ok"`
	RenderedFrames    []string `json:"rendered_frames"`
	Failures          []string `json:"failures"`
}

func probeVideoDuration(videoPath string) float64 {
	ffprobe := config.ResolveBin("ffprobe")
	if ffprobe == "" {
		return 0
	}
	out, err := exec.Command(ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", videoPath).Output()
	if err != nil {
		return 0
	}
	var payload struct {
		Format struct {
			Duration string `json:"duration"`
		} `json:"format"`
	}
	if json.Unmarshal(out, &payload) != nil {
		return 0
	}
	var d float64
	_, _ = fmt.Sscanf(payload.Format.Duration, "%f", &d)
	return math.Round(d*10000) / 10000
}

type samplePoint struct {
	label string
	ts    float64
}

func pickVerificationTimestamps(events []Event, duration float64, nSamples int) []samplePoint {
	var dlg, gfx []Event
	for _, ev := range events {
		if ev.IsComment || strings.Contains(ev.Text, `\p1`) {
			continue
		}
		if ev.Style == "Dialogue" || ev.Style == "Host" || ev.Style == "Whisper" {
			dlg = append(dlg, ev)
		} else if !sourceSubStyles[ev.Style] && ev.Style != "SubCover" && ev.Style != "Default" {
			gfx = append(gfx, ev)
		}
	}

	var picked []samplePoint
	var usedTS []float64
	addUnique := func(tag string, ts float64) bool {
		if ts <= 0.5 || ts >= duration-0.5 {
			return false
		}
		for _, prev := range usedTS {
			if math.Abs(ts-prev) < 18.0 {
				return false
			}
		}
		usedTS = append(usedTS, ts)
		picked = append(picked, samplePoint{label: tag, ts: math.Round(ts*1000) / 1000})
		return true
	}

	cardQuota := max(2, nSamples/3)
	for _, g := range gfx {
		if len(picked) >= cardQuota {
			break
		}
		gs, ge := float64(g.StartMS)/1000, float64(g.EndMS)/1000
		for _, d := range dlg {
			ds, de := float64(d.StartMS)/1000, float64(d.EndMS)/1000
			if min(ge, de)-max(gs, ds) >= 0.35 {
				mid := 0.5 * (max(gs, ds) + min(ge, de))
				if addUnique("card_plus_dialogue", mid) {
					break
				}
			}
		}
	}

	for _, d := range dlg {
		plain := reASSTag.ReplaceAllString(d.Text, "")
		if len(reSpeakerTag.FindAllString(plain, -1)) >= 2 {
			mid := 0.5 * (float64(d.StartMS) + float64(d.EndMS)) / 1000.0
			if addUnique("dual_speaker", mid) {
				break
			}
		}
	}

	var late []Event
	for _, d := range dlg {
		s := float64(d.StartMS) / 1000.0
		if s >= 0.85*duration && s <= 0.97*duration {
			late = append(late, d)
		}
	}
	if len(late) > 0 {
		d := late[len(late)/2]
		addUnique("late_act_sync", 0.5*(float64(d.StartMS)+float64(d.EndMS))/1000.0)
	}

	if len(dlg) > 0 {
		step := max(1, len(dlg)/(nSamples+1))
		for idx := step / 2; idx < len(dlg) && len(picked) < nSamples; idx += step {
			d := dlg[idx]
			addUnique(fmt.Sprintf("dialogue_%04d", idx), 0.5*(float64(d.StartMS)+float64(d.EndMS))/1000.0)
		}
	}

	sort.Slice(picked, func(i, j int) bool { return picked[i].ts < picked[j].ts })
	if len(picked) > nSamples {
		picked = picked[:nSamples]
	}
	return picked
}

func renderContactStrip(ffmpegBin, videoPath, safeASS string, centerTS float64, outJPG string) error {
	tmpDir, err := os.MkdirTemp("", "fansub_strip_")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	var frames []image.Image
	for idx, k := range []int{-2, -1, 0, 1, 2} {
		ts := math.Max(0.0, centerTS+float64(k)*0.2)
		framePath := filepath.Join(tmpDir, fmt.Sprintf("f_%d.jpg", idx))
		cmd := exec.Command(ffmpegBin, "-y", "-v", "error", "-ss", fmt.Sprintf("%.3f", ts),
			"-copyts", "-i", videoPath, "-vf", fmt.Sprintf("ass=%s,scale=640:360", safeASS),
			"-frames:v", "1", "-q:v", "3", framePath)
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("ffmpeg strip frame: %w (%s)", err, string(out))
		}
		f, err := os.Open(framePath)
		if err != nil {
			return err
		}
		img, err := jpeg.Decode(f)
		_ = f.Close()
		if err != nil {
			return err
		}
		rgba := image.NewRGBA(image.Rect(0, 0, 640, 360))
		draw.Draw(rgba, rgba.Bounds(), img, img.Bounds().Min, draw.Src)
		DrawBadgeLabel(rgba, image.Rect(0, 0, 230, 32), fmt.Sprintf("t=%.2fs (%+d)", ts, k), 2)
		frames = append(frames, rgba)
	}

	strip := image.NewRGBA(image.Rect(0, 0, 640*len(frames), 360))
	for i, fr := range frames {
		dst := image.Rect(i*640, 0, (i+1)*640, 360)
		draw.Draw(strip, dst, fr, image.Point{}, draw.Src)
	}
	if err := os.MkdirAll(filepath.Dir(outJPG), 0o755); err != nil {
		return err
	}
	outFile, err := os.Create(outJPG)
	if err != nil {
		return err
	}
	defer outFile.Close()
	return jpeg.Encode(outFile, strip, &jpeg.Options{Quality: 88})
}

func RunVerify(video, assFile, glossaryPath, outdir string, samples int, contactTS *float64, allowHangul, requireSourceSub bool) (VerifyReport, error) {
	apath, _ := filepath.Abs(assFile)
	vpath, _ := filepath.Abs(video)
	failures := []string{}
	renderedFiles := []string{}

	rawBytes, err := os.ReadFile(apath)
	if err != nil {
		return VerifyReport{Passed: false, ASSFile: apath, Video: vpath, Failures: []string{err.Error()}}, err
	}
	if bytes.HasPrefix(rawBytes, []byte{0xef, 0xbb, 0xbf}) {
		failures = append(failures, "ASS file starts with UTF-8 BOM")
	} else if !bytes.HasPrefix(rawBytes, []byte("[Script Info]")) {
		failures = append(failures, "ASS file byte 0 is not `[Script Info]`")
	}

	text := string(rawBytes)
	if !strings.Contains(text, "PlayResX: 1920") || !strings.Contains(text, "PlayResY: 1080") {
		failures = append(failures, "Missing PlayResX: 1920 / PlayResY: 1080")
	}
	if strings.Contains(text, "PingFang SC") {
		failures = append(failures, "Forbidden font `PingFang SC` detected (breaks libass on macOS; use `Hiragino Sans GB`)")
	}

	ffprobe := config.ResolveBin("ffprobe")
	if ffprobe == "" {
		failures = append(failures, "ffprobe not found on PATH")
	} else {
		out, err := exec.Command(ffprobe, "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", apath).CombinedOutput()
		if err != nil || !strings.Contains(string(out), `"ass"`) {
			failures = append(failures, fmt.Sprintf("ffprobe failed to recognize ASS stream: %s", strings.TrimSpace(string(out))))
		}
	}

	doc := Parse(text)
	val := doc.Validate()
	overlaps := doc.CheckOverlaps(true, 0)
	if val.ErrorCount > 0 {
		failures = append(failures, fmt.Sprintf("ass_validate reported %d error(s)", val.ErrorCount))
	}
	if len(overlaps) > 0 {
		failures = append(failures, fmt.Sprintf("ass_check_overlaps(layer_strict=True) reported %d same-layer overlap(s)", len(overlaps)))
	}

	var events, dlgEvents, srcSubEvents []Event
	var untagged []int
	var hangulLeaks []string
	speakerSeen := make(map[string]struct{})

	for _, ev := range doc.Events {
		if !ev.IsComment {
			events = append(events, ev)
		}
	}
	for _, ev := range events {
		if dialogueStyles[ev.Style] && !strings.Contains(ev.Text, `\p1`) {
			dlgEvents = append(dlgEvents, ev)
		}
		if sourceSubStyles[ev.Style] {
			srcSubEvents = append(srcSubEvents, ev)
		}
	}
	for idx, ev := range dlgEvents {
		plain := strings.TrimSpace(reASSTag.ReplaceAllString(ev.Text, ""))
		if plain == "" {
			continue
		}
		matches := reSpeakerTag.FindAllStringSubmatch(plain, -1)
		if len(matches) == 0 {
			untagged = append(untagged, idx)
		} else {
			for _, m := range matches {
				speakerSeen[strings.TrimSpace(m[1])] = struct{}{}
			}
		}
	}

	if !allowHangul {
		for idx, ev := range events {
			if sourceSubStyles[ev.Style] || strings.Contains(ev.Text, `\p1`) {
				continue
			}
			plain := reASSTag.ReplaceAllString(ev.Text, "")
			if reHangul.MatchString(plain) {
				clip := plain
				if len([]rune(clip)) > 60 {
					clip = string([]rune(clip)[:60])
				}
				hangulLeaks = append(hangulLeaks, fmt.Sprintf("event#%d: %s", idx, clip))
			}
		}
	}

	if len(dlgEvents) == 0 {
		failures = append(failures, "Zero spoken Dialogue events found in ASS file")
	} else if len(untagged) > 0 {
		lim := min(5, len(untagged))
		failures = append(failures, fmt.Sprintf("%d/%d Dialogue events lack visible `【讲话人】` prefix (first: %v)", len(untagged), len(dlgEvents), untagged[:lim]))
	}
	if requireSourceSub && len(srcSubEvents) < max(1, int(0.95*float64(len(dlgEvents)))) {
		failures = append(failures, fmt.Sprintf("Missing original-language SourceSub lines: got %d for %d Dialogue lines", len(srcSubEvents), len(dlgEvents)))
	}
	if len(hangulLeaks) > 0 {
		lim := min(3, len(hangulLeaks))
		failures = append(failures, fmt.Sprintf("%d untranslated Hangul leak(s) detected: %v", len(hangulLeaks), hangulLeaks[:lim]))
	}

	if glossaryPath != "" {
		if g, err := domain.LoadGlossary(glossaryPath); err == nil {
			valid := make(map[string]struct{}, len(g.Cast)+3)
			for _, s := range g.CastWhitelist() {
				valid[s] = struct{}{}
			}
			var unknown []string
			for spk := range speakerSeen {
				if _, ok := valid[spk]; !ok {
					unknown = append(unknown, spk)
				}
			}
			sort.Strings(unknown)
			if len(unknown) > 0 {
				failures = append(failures, fmt.Sprintf("Speakers outside glossary whitelist: %v", unknown))
			}
			var badTerms []string
			for _, bt := range g.ForbiddenTerms {
				if bt != "" && strings.Contains(text, bt) {
					badTerms = append(badTerms, bt)
				}
			}
			if len(badTerms) > 0 {
				failures = append(failures, fmt.Sprintf("Forbidden non-canonical terms present: %v", badTerms))
			}
		}
	}

	seconvOK := false
	if seconv := config.ResolveBin("seconv"); seconv != "" {
		if exec.Command(seconv, "info", apath, "--json").Run() == nil {
			seconvOK = true
		}
	}

	if samples > 0 {
		if _, err := os.Stat(vpath); err == nil {
			ffmpeg := config.ResolveBin("ffmpeg")
			dur := probeVideoDuration(vpath)
			rdir := outdir
			if rdir == "" {
				rdir, _ = os.MkdirTemp("", "fansub_verify_")
			} else {
				rdir, _ = filepath.Abs(rdir)
				_ = os.MkdirAll(rdir, 0o755)
			}
			safeFile, err := os.CreateTemp("", "fansub_safe_*.ass")
			if err == nil {
				safePath := safeFile.Name()
				_, _ = safeFile.Write(rawBytes)
				_ = safeFile.Close()
				defer os.Remove(safePath)

				pts := pickVerificationTimestamps(events, dur, samples)
				for k, pt := range pts {
					outJPG := filepath.Join(rdir, fmt.Sprintf("r%02d_%s_%ds.jpg", k+1, pt.label, int(pt.ts)))
					cmd := exec.Command(ffmpeg, "-y", "-v", "error", "-ss", fmt.Sprintf("%.3f", pt.ts),
						"-copyts", "-i", vpath, "-vf", "ass="+safePath, "-frames:v", "1", "-q:v", "3", outJPG)
					if out, err := cmd.CombinedOutput(); err != nil {
						failures = append(failures, fmt.Sprintf("ffmpeg render failed at %.2fs: %v (%s)", pt.ts, err, strings.TrimSpace(string(out))))
						continue
					}
					if info, err := os.Stat(outJPG); err != nil || info.Size() < 5000 {
						failures = append(failures, fmt.Sprintf("Rendered frame %s is empty or corrupted", outJPG))
					} else {
						renderedFiles = append(renderedFiles, outJPG)
					}
				}
				if contactTS != nil {
					stripJPG := filepath.Join(rdir, fmt.Sprintf("contact_strip_%ds.jpg", int(*contactTS)))
					if err := renderContactStrip(ffmpeg, vpath, safePath, *contactTS, stripJPG); err != nil {
						failures = append(failures, err.Error())
					} else {
						renderedFiles = append(renderedFiles, stripJPG)
					}
				}
			}
		}
	}

	uniqueSpeakers := make([]string, 0, len(speakerSeen))
	for s := range speakerSeen {
		uniqueSpeakers = append(uniqueSpeakers, s)
	}
	sort.Strings(uniqueSpeakers)

	tagged := len(dlgEvents) - len(untagged)
	rep := VerifyReport{
		Passed:            len(failures) == 0,
		ASSFile:           apath,
		Video:             vpath,
		TotalEvents:       len(events),
		DialogueEvents:    len(dlgEvents),
		SourceSubEvents:   len(srcSubEvents),
		SpeakerTagged:     fmt.Sprintf("%d/%d (%.1f%%)", tagged, len(dlgEvents), 100.0*float64(tagged)/float64(max(1, len(dlgEvents)))),
		UniqueSpeakers:    uniqueSpeakers,
		SameLayerOverlaps: len(overlaps),
		ValidateErrors:    val.ErrorCount,
		ValidateWarnings:  val.WarningCount,
		HangulLeaks:       len(hangulLeaks),
		SEConvInfoOK:      seconvOK,
		RenderedFrames:    renderedFiles,
		Failures:          failures,
	}
	if outdir != "" {
		absOut, _ := filepath.Abs(outdir)
		_ = domain.WriteJSONAtomic(filepath.Join(absOut, "qc_report.json"), rep)
	}
	return rep, nil
}
