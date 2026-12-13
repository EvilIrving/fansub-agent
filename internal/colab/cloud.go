package colab

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/EvilIrving/fansub-agent/internal/ass"
	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
	"github.com/EvilIrving/fansub-agent/internal/media"
)

func cloudLog(msg string) {
	ts := time.Now().Format("15:04:05")
	fmt.Fprintf(os.Stderr, "[%s] [fansub-cloud] %s\n", ts, msg)
}

func dirSizeMB(path string) float64 {
	var total int64
	_ = filepath.Walk(path, func(_ string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			total += info.Size()
		}
		return nil
	})
	return float64(int64((float64(total)/1e6)*10)) / 10.0
}

type StatusReport struct {
	ConfigPath    string             `json:"config_path"`
	Colab         config.ColabConfig `json:"colab"`
	LocalModelsMB map[string]float64 `json:"local_models_mb"`
	ActiveRuntime []Runtime          `json:"active_runtimes"`
	ColabUsage    string             `json:"colab_usage,omitempty"`
}

var newCloudMCP = NewMCPClient

var gpuTiers = []string{"H100", "A100", "L4", "G4", "T4"}

func gpuFallbackOrder(start string) []string {
	norm := strings.ToUpper(strings.TrimSpace(start))
	if norm == "" {
		return append([]string(nil), gpuTiers...)
	}
	for i, tier := range gpuTiers {
		if tier == norm {
			return append([]string(nil), gpuTiers[i:]...)
		}
	}
	return []string{norm}
}

func isGPUFallbackErr(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "precondition") ||
		strings.Contains(msg, "resource_exhausted") ||
		strings.Contains(msg, "quota") ||
		strings.Contains(msg, "accelerator") ||
		strings.Contains(msg, "unavailable")
}

func acquireWithGPUFallback(lease *RuntimeLease, startGPU string) (string, error) {
	if lease.ExplicitRuntime != "" {
		return startGPU, lease.Acquire()
	}
	order := gpuFallbackOrder(startGPU)
	var lastErr error
	for idx, acc := range order {
		lease.Accelerator = acc
		if idx > 0 {
			cloudLog(fmt.Sprintf("GPU %s unavailable (%v), falling back to %s", order[idx-1], lastErr, acc))
		}
		err := lease.Acquire()
		if err == nil {
			return acc, nil
		}
		lastErr = err
		if !isGPUFallbackErr(err) {
			return acc, err
		}
	}
	return startGPU, lastErr
}

func needsAudio(wd string, skipVocals, force bool) bool {
	if force {
		return true
	}
	if !fileExists(filepath.Join(wd, "cloud.done")) || !fileExists(filepath.Join(wd, "asr_cues.json")) {
		return true
	}
	if !skipVocals && !fileExists(filepath.Join(wd, "vocals_16k.wav")) {
		return true
	}
	return false
}

func Status(cfg config.Config) (StatusReport, error) {
	home := config.HomeDir()
	mcp := newCloudMCP(cfg.Colab.Project)
	rts, err := mcp.ListRuntimes()
	if err != nil {
		return StatusReport{}, fmt.Errorf("list colab runtimes: %w", err)
	}
	usage := ""
	if colabBin := config.ResolveBin("colab"); colabBin != "" {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		cmd := exec.CommandContext(ctx, colabBin, "usage")
		cmd.Stdin = strings.NewReader("")
		if out, err := cmd.CombinedOutput(); err == nil {
			usage = strings.TrimSpace(string(out))
		}
		cancel()
	}
	if rts == nil {
		rts = []Runtime{}
	}
	return StatusReport{
		ConfigPath: config.ConfigPath(),
		Colab:      cfg.Colab,
		LocalModelsMB: map[string]float64{
			"crispasr":   dirSizeMB(filepath.Join(home, ".cache", "crispasr")),
			"uvr-models": dirSizeMB(filepath.Join(home, ".local", "share", "fansub-tools", "uvr-models")),
		},
		ActiveRuntime: rts,
		ColabUsage:    usage,
	}, nil
}

func SyncModels(cfg config.Config, bucket, prefix string, dryRun bool) (map[string]any, error) {
	bkt := config.NormalizeBucket(bucket)
	if bkt == "" {
		bkt = config.NormalizeBucket(cfg.Colab.GCSBucket)
	}
	if bkt == "" {
		return nil, fmt.Errorf("missing GCS bucket name; pass --bucket gs://... or configure colab.gcs_bucket")
	}
	pfx := strings.Trim(prefix, "/")
	if pfx == "" {
		pfx = strings.Trim(cfg.Colab.GCSPrefix, "/")
	}
	if pfx == "" {
		pfx = "fansub-cloud-cache"
	}

	home := config.HomeDir()
	sources := []struct {
		sub string
		dir string
	}{
		{"crispasr", filepath.Join(home, ".cache", "crispasr")},
		{"uvr-models", filepath.Join(home, ".local", "share", "fansub-tools", "uvr-models")},
	}

	tok, err := defaultTokens.Get(false)
	if err != nil {
		return nil, err
	}
	var uploaded, skipped []string
	var totalBytes int64

	for _, src := range sources {
		entries, err := os.ReadDir(src.dir)
		if err != nil {
			continue
		}
		for _, ent := range entries {
			if ent.IsDir() || strings.HasPrefix(ent.Name(), ".") || strings.HasSuffix(ent.Name(), ".src") {
				continue
			}
			full := filepath.Join(src.dir, ent.Name())
			info, err := ent.Info()
			if err != nil || info.Size() == 0 {
				continue
			}
			objName := pfx + "/" + src.sub + "/" + ent.Name()
			rSize, exists, hErr := gcsHeadSize(bkt, objName, tok)
			if hErr == nil && exists && rSize == info.Size() {
				skipped = append(skipped, objName)
				continue
			}
			totalBytes += info.Size()
			if !dryRun {
				if err := gcsUploadFile(bkt, objName, full, tok); err != nil {
					return nil, err
				}
			}
			uploaded = append(uploaded, fmt.Sprintf("%s (%.1f MB)", objName, float64(info.Size())/1e6))
		}
	}

	if !dryRun {
		_ = config.SaveLegacyCloud(config.CloudLegacyConfig{
			Project:   cfg.Colab.Project,
			GCSBucket: bkt,
			GCSPrefix: pfx,
			Region:    cfg.Colab.Region,
			GPU:       cfg.Colab.GPU,
		})
	}
	return map[string]any{
		"bucket":    "gs://" + bkt + "/" + pfx,
		"dry_run":   dryRun,
		"uploaded":  uploaded,
		"skipped":   len(skipped),
		"upload_mb": float64(int64(float64(totalBytes)/1e6*10)) / 10.0,
	}, nil
}

func warmAudioRuntime(lease *RuntimeLease, bucket, prefix string) error {
	url, tok, err := lease.RefreshConn()
	if err != nil {
		return err
	}
	if err := ProxyMkdir(url, tok, "content/fansub_job"); err != nil {
		return err
	}
	if bucket != "" {
		if adc, gErr := defaultTokens.Get(false); gErr == nil {
			_ = ProxyPutBytes(url, tok, "content/fansub_job/.gcs_token", []byte(adc), true)
		}
	}
	setupCode := fmt.Sprintf(`
import os, subprocess
from pathlib import Path
d = Path("/content/fansub_job")
done = d / "setup.done"
if done.exists(): done.unlink()
script = '''import json, os, shutil, subprocess, tarfile, urllib.parse, urllib.request
from pathlib import Path
JOB = Path("/content/fansub_job")
CACHE = Path("/content/fansub-cache")
BIN_DIR = CACHE / "bin"
for s in ("uvr-models", "crispasr", "bin"):
    (CACHE / s).mkdir(parents=True, exist_ok=True)
gcs_bucket, gcs_prefix = %q, %q
tok_file = JOB / ".gcs_token"
tok = tok_file.read_text().strip() if tok_file.exists() else ""
if gcs_bucket and tok:
    params = urllib.parse.urlencode({"prefix": gcs_prefix.strip("/") + "/"})
    req = urllib.request.Request(f"https://storage.googleapis.com/storage/v1/b/{gcs_bucket}/o?{params}", headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        items = json.loads(resp.read().decode("utf-8")).get("items", [])
    for it in items:
        name = it["name"]
        if name.endswith("/"): continue
        rel = name[len(gcs_prefix.strip("/")):].lstrip("/")
        dest = CACHE / rel
        sz = int(it.get("size", -1))
        if dest.exists() and dest.stat().st_size == sz:
            print(f"CACHED: {rel}", flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.parse.quote(name, safe="")
        dreq = urllib.request.Request(f"https://storage.googleapis.com/storage/v1/b/{gcs_bucket}/o/{q}?alt=media", headers={"Authorization": f"Bearer {tok}"})
        with urllib.request.urlopen(dreq, timeout=300) as resp, open(dest, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        print(f"GCS->NVMe: {rel} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)

archive = CACHE / "bin" / "crispasr-linux-x86_64-cuda13.tar.gz"
if archive.exists() and not list(BIN_DIR.rglob("crispasr")):
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(BIN_DIR)
for c in BIN_DIR.rglob("crispasr"):
    if c.is_file():
        os.chmod(c, 0o755)

if not shutil.which("audio-separator"):
    if shutil.which("uv"):
        subprocess.run(["uv", "pip", "install", "--system", "-q", "audio-separator[gpu]"], check=True)
    else:
        subprocess.run(["pip", "install", "-q", "audio-separator[gpu]"], check=True)
Path("/content/fansub_job/setup.done").write_text("OK")
print("SETUP_COMPLETE", flush=True)
'''
(d / "setup_worker.py").write_text(script)
p = subprocess.Popen(["python3", "-u", str(d / "setup_worker.py")], stdout=open(d / "setup.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
print("SETUP_PID", p.pid, flush=True)
`, bucket, prefix)

	if _, err := lease.Exec(setupCode); err != nil {
		return err
	}
	cloudLog("Warming persistent GCS cache -> NVMe (detached)...")
	for {
		time.Sleep(12 * time.Second)
		st, err := lease.Exec(`from pathlib import Path
import subprocess
d = Path("/content/fansub_job")
done = (d / "setup.done").read_text() if (d / "setup.done").exists() else ""
alive = subprocess.run(["pgrep", "-f", "setup_worker.py"], capture_output=True, text=True).stdout.strip()
tail = (d / "setup.log").read_text(errors="replace").splitlines()[-2:] if (d / "setup.log").exists() else []
state = "DONE" if done else ("RUN" if alive else "DEAD")
print("SETUP", state, "|", " ; ".join(tail))`)
		if err != nil {
			return err
		}
		cloudLog(strings.TrimSpace(st))
		if strings.Contains(st, "SETUP DONE") {
			return nil
		}
		if strings.Contains(st, "SETUP DEAD") {
			return fmt.Errorf("Colab setup worker died without setup.done: %s", strings.TrimSpace(st))
		}
	}
}

type AudioOpts struct {
	Workdir      string
	GPU          string
	Lang         string
	Backend      string
	Quant        string
	VocalModel   string
	BeamSize     int
	UseVocalStem bool
	GlossaryPath string
	MaxLen       int
	Bucket       string
	SkipVocals   bool
	SkipASR      bool
	Keep         bool
	Session      string
	MaxRestarts  int
	Force        bool
}

func RunAudio(cfg config.Config, opts AudioOpts) (map[string]any, error) {
	if opts.GPU == "" {
		opts.GPU = cfg.Colab.GPU
	}
	if opts.GPU == "" {
		opts.GPU = "H100"
	}
	if opts.Lang == "" {
		opts.Lang = "en"
	}
	if opts.Backend == "" {
		opts.Backend = "qwen3-1.7b"
	}
	if opts.Quant == "" {
		opts.Quant = "f16"
	}
	if opts.VocalModel == "" {
		opts.VocalModel = "vocals_mel_band_roformer.ckpt"
	}
	if opts.MaxLen <= 0 {
		opts.MaxLen = 44
	}
	if opts.MaxRestarts <= 0 {
		opts.MaxRestarts = cfg.Colab.MaxRestarts
		if opts.MaxRestarts <= 0 {
			opts.MaxRestarts = 3
		}
	}

	wd, err := filepath.Abs(opts.Workdir)
	if err != nil {
		return nil, err
	}
	doneFlag := filepath.Join(wd, "cloud.done")
	if !needsAudio(wd, opts.SkipVocals, opts.Force) {
		cloudLog(fmt.Sprintf("Skipping %s (cloud.done checkpoint already complete)", filepath.Base(wd)))
		var doneObj any
		if rb, err := os.ReadFile(doneFlag); err == nil {
			_ = json.Unmarshal(rb, &doneObj)
		}
		return map[string]any{"workdir": wd, "skipped": true, "cloud_done": doneObj}, nil
	}

	var srcVideo string
	if mb, err := os.ReadFile(filepath.Join(wd, "meta.json")); err == nil {
		var meta domain.Meta
		if json.Unmarshal(mb, &meta) == nil {
			srcVideo = meta.Path
		}
	}
	wav16 := filepath.Join(wd, "audio_16k_pts.wav")
	wav44 := filepath.Join(wd, "audio_44k_pts.wav")
	if (srcVideo == "" || !fileExists(srcVideo)) && (!opts.SkipASR && !fileExists(wav16)) {
		return nil, fmt.Errorf("missing source video in meta.json and missing %s", wav16)
	}

	var ctx string
	if opts.GlossaryPath != "" && fileExists(opts.GlossaryPath) {
		g, err := domain.LoadGlossary(opts.GlossaryPath)
		if err != nil {
			return nil, err
		}
		ctx = media.BuildHotwordContext(g, opts.Lang)
	}

	gcsBucket := config.NormalizeBucket(opts.Bucket)
	if gcsBucket == "" {
		gcsBucket = config.NormalizeBucket(cfg.Colab.GCSBucket)
	}
	gcsPrefix := strings.Trim(cfg.Colab.GCSPrefix, "/")
	if gcsPrefix == "" {
		gcsPrefix = "fansub-cloud-cache"
	}

	stage := filepath.Join(wd, ".cloud_stage")
	if err := os.MkdirAll(stage, 0o755); err != nil {
		return nil, err
	}
	ffmpeg := config.ResolveBin("ffmpeg")
	if ffmpeg == "" {
		return nil, fmt.Errorf("ffmpeg binary not found in PATH")
	}
	srcAudio := filepath.Join(stage, "source_audio.mka")
	if srcVideo != "" && fileExists(srcVideo) {
		if st, err := os.Stat(srcAudio); err != nil || st.Size() == 0 {
			if out, err := exec.Command(ffmpeg, "-y", "-v", "error", "-i", srcVideo, "-vn", "-c:a", "copy", srcAudio).CombinedOutput(); err != nil {
				return nil, fmt.Errorf("ffmpeg extract .mka: %w (%s)", err, string(out))
			}
		}
	}

	jobCfg := map[string]any{
		"lang":           opts.Lang,
		"backend":        opts.Backend,
		"quant":          opts.Quant,
		"vocal_model":    opts.VocalModel,
		"beam_size":      opts.BeamSize,
		"use_vocal_stem": opts.UseVocalStem,
		"max_len":        opts.MaxLen,
		"context":        ctx,
		"skip_vocals":    opts.SkipVocals,
		"skip_asr":       opts.SkipASR,
		"gcs_bucket":     gcsBucket,
		"gcs_prefix":     gcsPrefix,
	}
	jobCfgBytes, _ := json.MarshalIndent(jobCfg, "", "  ")

	var srcSize int64
	if st, err := os.Stat(srcAudio); err == nil {
		srcSize = st.Size()
	}
	epKey := fmt.Sprintf("%s:%d", filepath.Base(wd), srcSize)

	explicitRT := ""
	if strings.HasPrefix(opts.Session, "runtimes/") {
		explicitRT = opts.Session
	}
	lease := &RuntimeLease{
		MCP:             newCloudMCP(cfg.Colab.Project),
		StatePath:       filepath.Join(wd, ".cloud_runtime.json"),
		Variant:         "VARIANT_GPU",
		Accelerator:     opts.GPU,
		ExplicitRuntime: explicitRT,
		LogFn:           cloudLog,
	}

	t0 := time.Now()
	defer lease.Release(opts.Keep)
	chosenGPU, err := acquireWithGPUFallback(lease, opts.GPU)
	if err != nil {
		return nil, err
	}
	opts.GPU = chosenGPU

	for {
		var summary map[string]any
		err := func() error {
			if err := warmAudioRuntime(lease, gcsBucket, gcsPrefix); err != nil {
				return err
			}
			if _, err := lease.Exec(fmt.Sprintf(`from pathlib import Path
d = Path('/content/fansub_job')
id_file = d / 'episode_key.txt'
prev = id_file.read_text().strip() if id_file.exists() else ''
if prev != %q:
    for p in d.iterdir():
        if p.name in ('setup.done', 'setup.log', 'setup_worker.py', '.gcs_token'):
            continue
        if p.is_file():
            p.unlink()
    id_file.write_text(%q)
    print('RESET_JOB_DIR', %q)
else:
    print('RESUME_JOB_DIR', %q)`, epKey, epKey, epKey, epKey)); err != nil {
				return err
			}

			url, tok, err := lease.RefreshConn()
			if err != nil {
				return err
			}
			if err := ProxyPutBytes(url, tok, "content/fansub_job/job_config.json", jobCfgBytes, true); err != nil {
				return err
			}
			if err := ProxyPutBytes(url, tok, "content/fansub_job/cloud_worker.py", embeddedCloudWorker, true); err != nil {
				return err
			}
			if fileExists(srcAudio) {
				if err := lease.UploadChunked(srcAudio, "content/fansub_job/source_audio.mka", 4); err != nil {
					return err
				}
			} else {
				if !opts.SkipASR && fileExists(wav16) {
					fl := filepath.Join(stage, "audio_16k.flac")
					if out, err := exec.Command(ffmpeg, "-y", "-v", "error", "-i", wav16, "-ac", "1", "-ar", "16000", fl).CombinedOutput(); err != nil {
						return fmt.Errorf("encode audio_16k.flac: %w (%s)", err, string(out))
					}
					if err := lease.UploadChunked(fl, "content/fansub_job/audio_16k.flac", 4); err != nil {
						return err
					}
				}
				if !opts.SkipVocals && fileExists(wav44) {
					fl := filepath.Join(stage, "audio_44k.flac")
					if out, err := exec.Command(ffmpeg, "-y", "-v", "error", "-i", wav44, "-ac", "2", "-ar", "44100", fl).CombinedOutput(); err != nil {
						return fmt.Errorf("encode audio_44k.flac: %w (%s)", err, string(out))
					}
					if err := lease.UploadChunked(fl, "content/fansub_job/audio_44k.flac", 4); err != nil {
						return err
					}
				}
			}

			launch, err := lease.Exec(`import subprocess
from pathlib import Path
d = Path('/content/fansub_job')
for f in ('worker.done', 'summary.json'):
    p = d / f
    if p.exists(): p.unlink()
p = subprocess.Popen(['python3', '-u', str(d / 'cloud_worker.py')], stdout=open(d / 'worker.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
print('LAUNCHED_PID', p.pid)`)
			if err != nil {
				return err
			}
			cloudLog(strings.TrimSpace(launch))

			for {
				time.Sleep(20 * time.Second)
				poll, err := lease.Exec(`from pathlib import Path
import subprocess
d = Path('/content/fansub_job')
done = (d / 'summary.json').read_text() if (d / 'summary.json').exists() else ''
alive = subprocess.run(['pgrep', '-f', 'cloud_worker.py'], capture_output=True, text=True).stdout.strip()
tail = (d / 'worker.log').read_text(errors='replace').splitlines()[-2:] if (d / 'worker.log').exists() else []
gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print('STATE', 'DONE' if done else ('RUN' if alive else 'DEAD'), gpu, ' | '.join(tail))
if done:
    print('SUMMARY_JSON:' + done)`)
				if err != nil {
					return err
				}
				var statusLine, sumRaw string
				for _, ln := range strings.Split(poll, "\n") {
					if strings.HasPrefix(ln, "SUMMARY_JSON:") {
						sumRaw = strings.TrimPrefix(ln, "SUMMARY_JSON:")
					} else if strings.HasPrefix(ln, "STATE ") {
						statusLine = ln
					}
				}
				if statusLine != "" {
					cloudLog(filepath.Base(wd) + " | " + statusLine)
				}
				if sumRaw != "" {
					_ = json.Unmarshal([]byte(sumRaw), &summary)
					break
				}
				if strings.Contains(statusLine, "STATE DEAD") {
					return fmt.Errorf("Colab worker died without summary.json: %s", poll)
				}
			}

			url, tok, err = lease.RefreshConn()
			if err != nil {
				return err
			}
			if !opts.SkipVocals {
				vocFlac := filepath.Join(stage, "vocals_16k.flac")
				if err := ProxyDownloadFile(url, tok, "content/fansub_job/vocals_16k.flac", vocFlac); err != nil {
					return err
				}
				vocWav := filepath.Join(wd, "vocals_16k.wav")
				vocTmp := filepath.Join(wd, "vocals_16k.tmp.wav")
				if out, err := exec.Command(ffmpeg, "-y", "-v", "error", "-i", vocFlac, "-ac", "1", "-ar", "16000", vocTmp).CombinedOutput(); err != nil {
					return fmt.Errorf("decode vocals_16k.wav: %w (%s)", err, string(out))
				}
				if err := os.Rename(vocTmp, vocWav); err != nil {
					return err
				}
			}
			if !opts.SkipASR {
				srtB, okS, err := ProxyGetBytes(url, tok, "content/fansub_job/asr_raw.srt")
				if err != nil {
					return err
				}
				jsonB, okJ, err := ProxyGetBytes(url, tok, "content/fansub_job/asr_raw.json")
				if err != nil {
					return err
				}
				if !okS || !okJ {
					return fmt.Errorf("missing asr_raw.srt or asr_raw.json on runtime")
				}
				srtPath := filepath.Join(wd, "asr_raw.srt")
				jsonPath := filepath.Join(wd, "asr_raw.json")
				if err := domain.WriteBytesAtomic(srtPath, srtB); err != nil {
					return err
				}
				if err := domain.WriteBytesAtomic(jsonPath, jsonB); err != nil {
					return err
				}
				cues, err := media.ParseASROutputs(srtPath, jsonPath, ctx)
				if err != nil {
					return err
				}
				if err := domain.WriteJSONAtomic(filepath.Join(wd, "asr_cues.json"), cues); err != nil {
					return err
				}
			}
			return nil
		}()

		if err == nil {
			if wErr := domain.WriteJSONAtomic(doneFlag, map[string]any{
				"runtime":    lease.RuntimeName,
				"gpu":        opts.GPU,
				"lang":       opts.Lang,
				"restarts":   lease.Restarts,
				"elapsed":    int(time.Since(t0).Seconds()),
				"summary":    summary,
				"updated_at": time.Now().Unix(),
			}); wErr != nil {
				return nil, wErr
			}
			_ = os.RemoveAll(stage)
			return map[string]any{
				"workdir":   wd,
				"runtime":   lease.RuntimeName,
				"kept":      opts.Keep,
				"restarts":  lease.Restarts,
				"elapsed_s": int(time.Since(t0).Seconds()),
				"summary":   summary,
			}, nil
		}
		if IsRuntimeLost(err) && lease.Restarts < opts.MaxRestarts {
			cloudLog(fmt.Sprintf("Recoverable runtime error: %v", err))
			if recErr := lease.Recover(opts.MaxRestarts); recErr != nil {
				return nil, recErr
			}
			continue
		}
		return nil, err
	}
}

type TranslateOpts struct {
	Workdirs      []string
	GlossaryPath  string
	Model         string
	Workers       int
	BatchSize     int
	SkipWebVerify bool
	Variant       string
	GPU           string
	Session       string
	Keep          bool
	MaxRestarts   int
	Force         bool
}

func RunCloudTranslate(cfg config.Config, opts TranslateOpts) (map[string]any, error) {
	if opts.Model == "" {
		opts.Model = cfg.LLM.Model
	}
	if opts.Workers <= 0 {
		opts.Workers = cfg.LLM.Workers
		if opts.Workers <= 0 {
			opts.Workers = 40
		}
	}
	if opts.BatchSize <= 0 {
		opts.BatchSize = cfg.LLM.BatchSize
		if opts.BatchSize <= 0 {
			opts.BatchSize = 45
		}
	}
	if opts.Variant == "" {
		opts.Variant = "VARIANT_CPU"
	}
	if opts.MaxRestarts <= 0 {
		opts.MaxRestarts = cfg.Colab.MaxRestarts
		if opts.MaxRestarts <= 0 {
			opts.MaxRestarts = 3
		}
	}

	var pending []string
	var epNames []string
	for _, w := range opts.Workdirs {
		aw, _ := filepath.Abs(w)
		epNames = append(epNames, filepath.Base(aw))
		if opts.Force || !fileExists(filepath.Join(aw, "dialogue_final_zh.json")) {
			pending = append(pending, aw)
		}
	}
	if len(pending) == 0 {
		cloudLog("All workdirs already have dialogue_final_zh.json; nothing to translate.")
		return map[string]any{"skipped": true, "episodes": epNames}, nil
	}

	apiKey := config.ResolveLLMAPIKey(cfg)
	if apiKey == "" {
		return nil, fmt.Errorf("missing LLM API key (configure ~/.config/fansub/config.json or FANSUB_LLM_API_KEY)")
	}
	searchKey, searchURL := config.ResolveSearchConfig(cfg)
	glossaryBytes, err := os.ReadFile(opts.GlossaryPath)
	if err != nil {
		return nil, err
	}

	tagToWd := make(map[string]string, len(pending))
	dialogueByTag := make(map[string][]byte, len(pending))
	var tags []string
	for idx, wd := range pending {
		duPath := filepath.Join(wd, "dialogue_unified.json")
		du, err := os.ReadFile(duPath)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", duPath, err)
		}
		var checkCues []domain.DialogueUnifiedCue
		if err := json.Unmarshal(du, &checkCues); err != nil {
			return nil, fmt.Errorf("invalid %s: %w", duPath, err)
		}
		tag := fmt.Sprintf("ep%02d_%s", idx, filepath.Base(wd))
		tagToWd[tag] = wd
		dialogueByTag[tag] = du
		tags = append(tags, tag)
	}

	acc := ""
	if opts.Variant == "VARIANT_GPU" {
		acc = opts.GPU
		if acc == "" {
			acc = "H100"
		}
	}
	explicitRT := ""
	if strings.HasPrefix(opts.Session, "runtimes/") {
		explicitRT = opts.Session
	}
	lease := &RuntimeLease{
		MCP:             newCloudMCP(cfg.Colab.Project),
		StatePath:       filepath.Join(pending[0], ".cloud_tr_runtime.json"),
		Variant:         opts.Variant,
		Accelerator:     acc,
		ExplicitRuntime: explicitRT,
		LogFn:           cloudLog,
	}

	t0 := time.Now()
	pulledShards := make(map[string]bool)
	defer lease.Release(opts.Keep)
	if _, err := acquireWithGPUFallback(lease, acc); err != nil {
		return nil, err
	}

	for {
		var statusObj map[string]any
		err := func() error {
			url, tok, err := lease.RefreshConn()
			if err != nil {
				return err
			}
			if err := ProxyMkdir(url, tok, "content/fansub_tr"); err != nil {
				return err
			}
			authPayload, _ := json.Marshal(map[string]string{
				"key":             apiKey,
				"search_api_key":  searchKey,
				"search_base_url": searchURL,
			})
			if err := ProxyPutBytes(url, tok, "content/fansub_tr/.auth.json", authPayload, true); err != nil {
				return err
			}
			if err := ProxyPutBytes(url, tok, "content/fansub_tr/glossary.json", glossaryBytes, true); err != nil {
				return err
			}
			if err := ProxyPutBytes(url, tok, "content/fansub_tr/worker.py", embeddedTranslateWorker, true); err != nil {
				return err
			}

			for _, tag := range tags {
				wd := tagToWd[tag]
				if err := ProxyMkdir(url, tok, "content/fansub_tr/"+tag); err != nil {
					return err
				}
				if err := ProxyMkdir(url, tok, "content/fansub_tr/"+tag+"/batches"); err != nil {
					return err
				}
				if err := ProxyPutBytes(url, tok, "content/fansub_tr/"+tag+"/dialogue_unified.json", dialogueByTag[tag], true); err != nil {
					return err
				}
				if gu, err := os.ReadFile(filepath.Join(wd, "graphics_unified.json")); err == nil {
					if err := ProxyPutBytes(url, tok, "content/fansub_tr/"+tag+"/graphics_unified.json", gu, true); err != nil {
						return err
					}
				} else if !os.IsNotExist(err) {
					return err
				}
				if vt, err := os.ReadFile(filepath.Join(wd, "verified_terms.json")); err == nil {
					if err := ProxyPutBytes(url, tok, "content/fansub_tr/"+tag+"/verified_terms.json", vt, true); err != nil {
						return err
					}
				} else if !os.IsNotExist(err) {
					return err
				}
				if bfs, _ := filepath.Glob(filepath.Join(wd, "batches", "p[12]_*.json")); len(bfs) > 0 {
					for _, bf := range bfs {
						bb, err := os.ReadFile(bf)
						if err != nil {
							return err
						}
						if err := ProxyPutBytes(url, tok, "content/fansub_tr/"+tag+"/batches/"+filepath.Base(bf), bb, true); err != nil {
							return err
						}
					}
				}
			}

			jobBytes, _ := json.Marshal(map[string]any{
				"episodes":        tags,
				"model":           opts.Model,
				"workers":         opts.Workers,
				"batch_size":      opts.BatchSize,
				"skip_web_verify": opts.SkipWebVerify,
				"llm": map[string]any{
					"base_url":                   cfg.LLM.BaseURL,
					"temperature":                cfg.LLM.Temperature,
					"reasoning_effort":           cfg.LLM.ReasoningEffort,
					"user_agent":                 cfg.LLM.UserAgent,
					"per_request_session_header": cfg.LLM.PerRequestSessionHeader,
					"session_header_name":        cfg.LLM.SessionHeaderName,
				},
			})
			if err := ProxyPutBytes(url, tok, "content/fansub_tr/job.json", jobBytes, true); err != nil {
				return err
			}

			launch, err := lease.Exec(`import os, subprocess
for f in ('/content/fansub_tr/all.done', '/content/fansub_tr/status.json'):
    if os.path.exists(f): os.remove(f)
os.chmod('/content/fansub_tr/.auth.json', 0o600)
p = subprocess.Popen(['python3', '-u', '/content/fansub_tr/worker.py'], stdout=open('/content/fansub_tr/worker.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
print('LAUNCHED_PID', p.pid)`)
			if err != nil {
				return err
			}
			cloudLog(fmt.Sprintf("Cloud translate launched (%d ep, workers=%d): %s", len(tags), opts.Workers, strings.TrimSpace(launch)))

			for {
				time.Sleep(15 * time.Second)
				u, t, err := lease.RefreshConn()
				if err != nil {
					return err
				}
				if raw, ok, _ := ProxyGetBytes(u, t, "content/fansub_tr/status.json"); ok {
					var st map[string]any
					if json.Unmarshal(raw, &st) == nil {
						cloudLog(fmt.Sprintf("TR | stage=%v p1=%v/%v p2=%v/%v",
							st["stage"], st["done_p1_shards"], st["total_p1_shards"], st["done_p2_shards"], st["total_p2_shards"]))
						if completed, ok := st["completed_shards"].([]any); ok {
							for _, item := range completed {
								rel, _ := item.(string)
								if rel == "" || pulledShards[rel] {
									continue
								}
								tag, subRel, found := strings.Cut(rel, "/")
								if !found {
									continue
								}
								wd := tagToWd[tag]
								if wd == "" {
									continue
								}
								if b, okB, err := ProxyGetBytes(u, t, "content/fansub_tr/"+rel); err != nil {
									return err
								} else if okB {
									if err := domain.WriteBytesAtomic(filepath.Join(wd, subRel), b); err != nil {
										return err
									}
									pulledShards[rel] = true
								}
							}
						}
					}
				}
				if doneRaw, ok, _ := ProxyGetBytes(u, t, "content/fansub_tr/all.done"); ok {
					_ = json.Unmarshal(doneRaw, &statusObj)
					break
				}
				alive, err := lease.Exec("import subprocess\nprint(subprocess.run(['pgrep','-f','fansub_tr/worker.py'], capture_output=True, text=True).stdout.strip() or 'DEAD')")
				if err != nil {
					return err
				}
				if strings.TrimSpace(alive) == "DEAD" {
					if doneRaw, ok, _ := ProxyGetBytes(u, t, "content/fansub_tr/all.done"); ok {
						_ = json.Unmarshal(doneRaw, &statusObj)
						break
					}
					wlog, _, _ := ProxyGetBytes(u, t, "content/fansub_tr/worker.log")
					return fmt.Errorf("cloud translate worker died: %s", string(wlog))
				}
			}

			url, tok, err = lease.RefreshConn()
			if err != nil {
				return err
			}
			for _, tag := range tags {
				wd := tagToWd[tag]
				for _, fname := range []string{"verified_terms.json", "dialogue_final_zh.json", "graphics_final_zh.json"} {
					b, ok, err := ProxyGetBytes(url, tok, "content/fansub_tr/"+tag+"/"+fname)
					if err != nil {
						return err
					}
					if ok {
						if fname == "graphics_final_zh.json" && fileExists(filepath.Join(wd, fname)) {
							continue
						}
						if err := domain.WriteBytesAtomic(filepath.Join(wd, fname), b); err != nil {
							return err
						}
					}
				}
			}
			return nil
		}()

		if err == nil {
			cloudLog(fmt.Sprintf("Cloud translate complete in %.1fs", time.Since(t0).Seconds()))
			return map[string]any{
				"runtime":    lease.RuntimeName,
				"episodes":   tags,
				"restarts":   lease.Restarts,
				"elapsed_s":  int(time.Since(t0).Seconds()),
				"status":     statusObj,
				"shards_out": len(pulledShards),
			}, nil
		}
		if IsRuntimeLost(err) && lease.Restarts < opts.MaxRestarts {
			cloudLog(fmt.Sprintf("Translate runtime lost (%v), restarting from shard checkpoints...", err))
			if recErr := lease.Recover(opts.MaxRestarts); recErr != nil {
				return nil, recErr
			}
			continue
		}
		return nil, err
	}
}

type PipelineOpts struct {
	Workdirs      []string
	GlossaryPath  string
	GPU           string
	Lang          string
	Model         string
	Workers       int
	BatchSize     int
	Mode          string
	OutASS        string
	SkipWebVerify bool
	MaxRestarts   int
	KeepWorkdir   bool
}

var runAudioStep = RunAudio
var runCloudTranslateStep = RunCloudTranslate

func RunPipeline(cfg config.Config, opts PipelineOpts) (map[string]any, error) {
	if opts.GPU == "" {
		opts.GPU = cfg.Colab.GPU
	}
	if opts.Lang == "" {
		opts.Lang = "en"
	}
	if opts.Mode == "" {
		opts.Mode = "raw"
	}

	wds := make([]string, len(opts.Workdirs))
	for i, w := range opts.Workdirs {
		abs, _ := filepath.Abs(w)
		wds[i] = abs
	}
	if opts.OutASS != "" && len(wds) > 1 {
		return nil, fmt.Errorf("--out-ass is only valid for a single workdir, got %d", len(wds))
	}

	lastAudioIdx := -1
	for idx, wd := range wds {
		if needsAudio(wd, false, false) {
			lastAudioIdx = idx
		}
	}

	audioResults := make(map[string]any)
	activeRT := ""
	defer func() {
		if activeRT != "" {
			_ = newCloudMCP(cfg.Colab.Project).DeleteRuntime(activeRT, true)
		}
	}()

	for idx, wd := range wds {
		keepRT := idx < lastAudioIdx
		res, err := runAudioStep(cfg, AudioOpts{
			Workdir:      wd,
			GPU:          opts.GPU,
			Lang:         opts.Lang,
			GlossaryPath: opts.GlossaryPath,
			Session:      activeRT,
			Keep:         keepRT,
			MaxRestarts:  opts.MaxRestarts,
		})
		if err != nil {
			if raw, rErr := os.ReadFile(filepath.Join(wd, ".cloud_runtime.json")); rErr == nil {
				var st leaseState
				if json.Unmarshal(raw, &st) == nil && st.RuntimeName != "" {
					activeRT = st.RuntimeName
				}
			}
			return nil, err
		}
		audioResults[filepath.Base(wd)] = res
		skipped, _ := res["skipped"].(bool)
		if keepRT {
			if rt, ok := res["runtime"].(string); ok && rt != "" {
				activeRT = rt
			}
		} else if !skipped {
			// RunAudio's defer only releases activeRT when it did not short-circuit on cloud.done.
			activeRT = ""
		}
	}
	if activeRT != "" {
		_ = newCloudMCP(cfg.Colab.Project).DeleteRuntime(activeRT, true)
		activeRT = ""
	}

	for _, wd := range wds {
		if !fileExists(filepath.Join(wd, "dialogue_unified.json")) {
			if _, err := media.RunFuse(wd, opts.GlossaryPath, true); err != nil {
				return nil, err
			}
		}
	}

	trRes, err := runCloudTranslateStep(cfg, TranslateOpts{
		Workdirs:      wds,
		GlossaryPath:  opts.GlossaryPath,
		Model:         opts.Model,
		Workers:       opts.Workers,
		BatchSize:     opts.BatchSize,
		SkipWebVerify: opts.SkipWebVerify,
		Variant:       "VARIANT_CPU",
		MaxRestarts:   opts.MaxRestarts,
	})
	if err != nil {
		return nil, err
	}

	built := make(map[string]any)
	parents := make(map[string]struct{})
	for _, wd := range wds {
		parents[filepath.Dir(wd)] = struct{}{}
		mb, err := os.ReadFile(filepath.Join(wd, "meta.json"))
		if err != nil {
			return nil, err
		}
		var meta domain.Meta
		if err := json.Unmarshal(mb, &meta); err != nil {
			return nil, err
		}
		ext := filepath.Ext(meta.Path)
		outASS := strings.TrimSuffix(meta.Path, ext) + ".ass"
		if opts.OutASS != "" {
			outASS = opts.OutASS
		}
		stem := strings.TrimSuffix(filepath.Base(meta.Path), ext)
		if !fileExists(outASS) {
			if _, err := ass.RunBuild(wd, opts.GlossaryPath, outASS, opts.Mode, "auto", stem); err != nil {
				return nil, err
			}
		}
		rep, err := ass.RunVerify(meta.Path, outASS, opts.GlossaryPath, filepath.Join(wd, "verify_renders"), 4, nil, false, false)
		if err != nil {
			return nil, err
		}
		built[filepath.Base(wd)] = map[string]any{"ass": outASS, "passed": rep.Passed, "overlaps": rep.SameLayerOverlaps}
		if !opts.KeepWorkdir && rep.Passed {
			_ = os.RemoveAll(wd)
		}
	}

	if !opts.KeepWorkdir {
		for parent := range parents {
			if filepath.Base(parent) == "_sub_work" {
				if ents, err := os.ReadDir(parent); err == nil {
					hasReal := false
					for _, e := range ents {
						if e.Name() != "glossary.json" {
							hasReal = true
							break
						}
					}
					if !hasReal {
						_ = os.RemoveAll(parent)
					}
				}
			}
		}
	}

	return map[string]any{"audio": audioResults, "translate": trRes, "built": built}, nil
}

func Stop(cfg config.Config, session string, stopAll bool) (map[string]any, error) {
	mcp := newCloudMCP(cfg.Colab.Project)
	var deleted []string
	if stopAll {
		rts, err := mcp.ListRuntimes()
		if err != nil {
			return nil, err
		}
		for _, rt := range rts {
			if rt.Name != "" {
				_ = mcp.DeleteRuntime(rt.Name, true)
				deleted = append(deleted, rt.Name)
			}
		}
		return map[string]any{"deleted": deleted}, nil
	}
	if session == "" {
		return nil, fmt.Errorf("pass --session runtimes/... or --all")
	}
	if err := mcp.DeleteRuntime(session, true); err != nil {
		return nil, err
	}
	return map[string]any{"deleted": []string{session}}, nil
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}
