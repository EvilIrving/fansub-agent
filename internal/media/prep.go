package media

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
)

var reSceneTime = regexp.MustCompile(`lavfi\.scd\.time:\s*([0-9.]+)`)

func ProbeMedia(path string) (domain.Meta, error) {
	ffprobe := config.ResolveBin("ffprobe")
	if ffprobe == "" {
		return domain.Meta{}, fmt.Errorf("ffprobe not found on PATH")
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		absPath = path
	}
	out, err := exec.Command(
		ffprobe,
		"-v", "error",
		"-show_entries", "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate",
		"-of", "json",
		absPath,
	).Output()
	if err != nil {
		return domain.Meta{}, fmt.Errorf("ffprobe %s: %w", absPath, err)
	}
	var payload struct {
		Format struct {
			Duration string `json:"duration"`
		} `json:"format"`
		Streams []struct {
			CodecType    string `json:"codec_type"`
			Width        int    `json:"width"`
			Height       int    `json:"height"`
			RFrameRate   string `json:"r_frame_rate"`
			AvgFrameRate string `json:"avg_frame_rate"`
		} `json:"streams"`
	}
	if err := json.Unmarshal(out, &payload); err != nil {
		return domain.Meta{}, err
	}
	dur, _ := strconv.ParseFloat(payload.Format.Duration, 64)
	w, h := 1920, 1080
	fps := 30.0
	fpsStr := "30/1"
	for _, s := range payload.Streams {
		if s.CodecType == "video" {
			if s.Width > 0 {
				w = s.Width
			}
			if s.Height > 0 {
				h = s.Height
			}
			if s.RFrameRate != "" {
				fpsStr = s.RFrameRate
			} else if s.AvgFrameRate != "" {
				fpsStr = s.AvgFrameRate
			}
			if numStr, denStr, ok := strings.Cut(fpsStr, "/"); ok {
				num, _ := strconv.ParseFloat(numStr, 64)
				den, _ := strconv.ParseFloat(denStr, 64)
				if den < 1 {
					den = 1
				}
				if num > 0 {
					fps = num / den
				}
			} else if v, err := strconv.ParseFloat(fpsStr, 64); err == nil && v > 0 {
				fps = v
			}
			break
		}
	}
	return domain.Meta{
		Path:        absPath,
		Width:       w,
		Height:      h,
		FPS:         math.Round(fps*1e6) / 1e6,
		FPSRational: fpsStr,
		Duration:    math.Round(dur*1e4) / 1e4,
	}, nil
}

func RunPrep(video, workdir string, scdetThreshold float64, noVocals, noProxy, force bool, maxPTSDriftSec float64) (domain.Meta, error) {
	if scdetThreshold <= 0 {
		scdetThreshold = 12.0
	}
	if maxPTSDriftSec <= 0 {
		maxPTSDriftSec = 0.15
	}
	ffmpeg := config.ResolveBin("ffmpeg")
	if ffmpeg == "" {
		return domain.Meta{}, fmt.Errorf("ffmpeg not found on PATH")
	}

	absWork, err := filepath.Abs(workdir)
	if err != nil {
		return domain.Meta{}, err
	}
	if err := os.MkdirAll(absWork, 0o755); err != nil {
		return domain.Meta{}, err
	}
	resolvedVid, err := filepath.EvalSymlinks(video)
	if err != nil {
		resolvedVid, _ = filepath.Abs(video)
	}
	if _, err := os.Stat(resolvedVid); err != nil {
		return domain.Meta{}, fmt.Errorf("video not found: %s", resolvedVid)
	}

	meta, err := ProbeMedia(resolvedVid)
	if err != nil {
		return domain.Meta{}, err
	}

	wav16 := filepath.Join(absWork, "audio_16k_pts.wav")
	wav44 := filepath.Join(absWork, "audio_44k_pts.wav")
	if force || !fileExists(wav16) {
		if err := runFFmpeg(ffmpeg, "-y", "-v", "error", "-i", resolvedVid, "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", wav16); err != nil {
			return domain.Meta{}, err
		}
	}
	if !noVocals && (force || !fileExists(wav44)) {
		if err := runFFmpeg(ffmpeg, "-y", "-v", "error", "-i", resolvedVid, "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", "44100", wav44); err != nil {
			return domain.Meta{}, err
		}
	}

	wavMeta, err := ProbeMedia(wav16)
	if err != nil {
		return domain.Meta{}, err
	}
	drift := math.Abs(wavMeta.Duration - meta.Duration)
	meta.Audio16kDuration = wavMeta.Duration
	meta.PTSDriftSec = math.Round(drift*1e4) / 1e4
	if drift > maxPTSDriftSec {
		return domain.Meta{}, fmt.Errorf("PTS audio drift gate failed: video=%.4fs vs wav=%.4fs (drift=%.4fs > %.4fs)",
			meta.Duration, wavMeta.Duration, drift, maxPTSDriftSec)
	}

	kfPath := filepath.Join(absWork, "keyframes.txt")
	shotsPath := filepath.Join(absWork, "shots.json")
	if force || !fileExists(kfPath) || !fileExists(shotsPath) {
		cmd := exec.Command(ffmpeg, "-v", "info", "-i", resolvedVid,
			"-vf", fmt.Sprintf("scale=320:180,scdet=threshold=%.2f", scdetThreshold),
			"-an", "-f", "null", "-")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			return domain.Meta{}, fmt.Errorf("ffmpeg scene detect failed: %w (%s)", err, strings.TrimSpace(stderr.String()))
		}
		cutTimes := []float64{0.0}
		for _, m := range reSceneTime.FindAllStringSubmatch(stderr.String(), -1) {
			t, err := strconv.ParseFloat(m[1], 64)
			if err != nil {
				continue
			}
			if t-cutTimes[len(cutTimes)-1] >= 0.25 {
				cutTimes = append(cutTimes, math.Round(t*1e4)/1e4)
			}
		}
		frameSet := make(map[int]struct{})
		var frames []int
		for _, t := range cutTimes {
			f := int(math.Round(t * meta.FPS))
			if _, ok := frameSet[f]; !ok {
				frameSet[f] = struct{}{}
				frames = append(frames, f)
			}
		}
		sort.Ints(frames)
		var kfBuf strings.Builder
		fmt.Fprintf(&kfBuf, "# keyframe format v1\nfps %.6f\n", meta.FPS)
		for _, f := range frames {
			fmt.Fprintf(&kfBuf, "%d\n", f)
		}
		if err := domain.WriteBytesAtomic(kfPath, []byte(kfBuf.String())); err != nil {
			return domain.Meta{}, err
		}

		bounds := append(append([]float64{}, cutTimes...), meta.Duration)
		var shots []domain.Shot
		for idx := 0; idx < len(bounds)-1; idx++ {
			st, en := bounds[idx], bounds[idx+1]
			if en <= st {
				continue
			}
			shots = append(shots, domain.Shot{
				ShotID:     idx,
				Start:      math.Round(st*1e4) / 1e4,
				End:        math.Round(en*1e4) / 1e4,
				StartFrame: int(math.Round(st * meta.FPS)),
				EndFrame:   int(math.Round(en * meta.FPS)),
			})
		}
		if err := domain.WriteJSONAtomic(shotsPath, shots); err != nil {
			return domain.Meta{}, err
		}
	}

	if shotsBytes, err := os.ReadFile(shotsPath); err == nil {
		var shots []domain.Shot
		if json.Unmarshal(shotsBytes, &shots) == nil {
			meta.ShotCount = len(shots)
		}
	}

	vocPath := filepath.Join(absWork, "vocals_16k.wav")
	if !noVocals && (force || !fileExists(vocPath)) {
		home := config.HomeDir()
		sepBin := config.ResolveBin("audio-separator", filepath.Join(home, ".local", "share", "fansub-v2", "venv", "bin", "audio-separator"))
		if sepBin == "" {
			return domain.Meta{}, fmt.Errorf("audio-separator not found for local vocal stem (use --no-vocals or cloud mode)")
		}
		uvrDir := filepath.Join(home, ".local", "share", "fansub-tools", "uvr-models")
		cmd := exec.Command(sepBin, wav44,
			"-m", "htdemucs.yaml",
			"--model_file_dir", uvrDir,
			"--single_stem", "Vocals",
			"--output_format", "WAV",
			"--sample_rate", "16000",
			"--chunk_duration", "600",
			"--output_dir", absWork,
			"--custom_output_names", `{"Vocals": "vocals_16k"}`,
		)
		if out, err := cmd.CombinedOutput(); err != nil {
			return domain.Meta{}, fmt.Errorf("audio-separator failed: %w (%s)", err, strings.TrimSpace(string(out)))
		}
	}

	proxyPath := filepath.Join(absWork, "proxy_540p.mp4")
	if !noProxy && (force || !fileExists(proxyPath)) {
		codec := "libx264"
		if runtime.GOOS == "darwin" {
			codec = "h264_videotoolbox"
		}
		if err := runFFmpeg(ffmpeg, "-y", "-v", "error", "-i", resolvedVid,
			"-vf", "scale=960:540", "-c:v", codec, "-b:v", "1800k", "-g", "30", "-an", proxyPath); err != nil {
			return domain.Meta{}, err
		}
	}

	if err := domain.WriteJSONAtomic(filepath.Join(absWork, "meta.json"), meta); err != nil {
		return domain.Meta{}, err
	}
	return meta, nil
}

func runFFmpeg(ffmpeg string, args ...string) error {
	out, err := exec.Command(ffmpeg, args...).CombinedOutput()
	if err != nil {
		return fmt.Errorf("ffmpeg failed: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}
