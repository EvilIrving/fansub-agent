package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/EvilIrving/fansub-agent/internal/ass"
	"github.com/EvilIrving/fansub-agent/internal/colab"
	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/media"
	"github.com/EvilIrving/fansub-agent/internal/pipeline"
	"github.com/EvilIrving/fansub-agent/internal/runner"
)

type stringSlice []string

func (s *stringSlice) String() string { return strings.Join(*s, ",") }
func (s *stringSlice) Set(val string) error {
	*s = append(*s, val)
	return nil
}

func parseInterleaved(fs *flag.FlagSet, args []string) error {
	var pos []string
	cur := args
	for {
		if err := fs.Parse(cur); err != nil {
			return err
		}
		rem := fs.Args()
		if len(rem) == 0 {
			break
		}
		if rem[0] == "--" {
			pos = append(pos, rem[1:]...)
			break
		}
		pos = append(pos, rem[0])
		cur = rem[1:]
	}
	if len(pos) > 0 {
		return fs.Parse(append([]string{"--"}, pos...))
	}
	return nil
}

func validateEnum(name, val string, allowed ...string) error {
	if slices.Contains(allowed, val) {
		return nil
	}
	return fmt.Errorf("invalid --%s %q (expected %s)", name, val, strings.Join(allowed, "|"))
}

func printJSON(v any, pretty bool) error {
	var b []byte
	var err error
	if pretty {
		b, err = json.MarshalIndent(v, "", "  ")
	} else {
		b, err = json.Marshal(v)
	}
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "fansub:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" {
		printTopUsage()
		if len(args) == 0 {
			return fmt.Errorf("missing subcommand")
		}
		return nil
	}

	cfg := config.Load()
	cmd, rest := args[0], args[1:]

	switch cmd {
	case "config":
		if len(rest) == 0 || rest[0] == "-h" || rest[0] == "--help" {
			fmt.Println("usage: fansub config <init|show>")
			if len(rest) == 0 {
				return fmt.Errorf("usage: fansub config <init|show>")
			}
			return nil
		}
		sub, subRest := rest[0], rest[1:]
		switch sub {
		case "init":
			fs := flag.NewFlagSet("config init", flag.ContinueOnError)
			force := fs.Bool("force", false, "overwrite existing config")
			if err := parseInterleaved(fs, subRest); err != nil {
				return err
			}
			p, err := config.Init(*force)
			if err != nil {
				return err
			}
			return printJSON(map[string]string{"config_path": p}, false)
		case "show":
			fs := flag.NewFlagSet("config show", flag.ContinueOnError)
			if err := parseInterleaved(fs, subRest); err != nil {
				return err
			}
			return printJSON(config.Redact(cfg), true)
		default:
			return fmt.Errorf("unknown config subcommand %q", sub)
		}

	case "doctor":
		fs := flag.NewFlagSet("doctor", flag.ContinueOnError)
		profile := fs.String("profile", "", "profile override (auto|gpu|colab|mac|cpu)")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		rep, err := runner.Doctor(cfg, *profile)
		if err != nil {
			return err
		}
		return printJSON(rep, true)

	case "run":
		fs := flag.NewFlagSet("run", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json path")
		fs.StringVar(glossary, "g", "", "glossary.json path")
		outASS := fs.String("out", "", "output .ass path")
		fs.StringVar(outASS, "o", "", "output .ass path")
		profile := fs.String("profile", "", "profile override (auto|gpu|colab|mac|cpu)")
		lang := fs.String("lang", "en", "source language")
		fs.StringVar(lang, "l", "en", "source language")
		mode := fs.String("mode", "raw", "auto|raw|cover|supplement")
		skipWeb := fs.Bool("skip-web-verify", false, "skip AnySearch")
		force := fs.Bool("force", false, "ignore caches")
		keepWork := fs.Bool("keep-workdir", false, "keep intermediate workdir in colab mode")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if fs.NArg() < 1 {
			return fmt.Errorf("usage: fansub run <video> [flags]")
		}
		if err := validateEnum("mode", *mode, "auto", "raw", "cover", "supplement"); err != nil {
			return err
		}
		if *profile != "" {
			if _, err := config.ParseProfile(*profile); err != nil {
				return err
			}
		}
		res, err := runner.RunEndToEnd(cfg, runner.RunOpts{
			Video:         fs.Arg(0),
			Workdir:       *workdir,
			GlossaryPath:  *glossary,
			OutASS:        *outASS,
			Profile:       *profile,
			Lang:          *lang,
			Mode:          *mode,
			SkipWebVerify: *skipWeb,
			Force:         *force,
			KeepWorkdir:   *keepWork,
		})
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "prep":
		fs := flag.NewFlagSet("prep", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		scdet := fs.Float64("scdet-threshold", 12.0, "scene detect threshold")
		noVocals := fs.Bool("no-vocals", false, "skip vocal separation")
		noProxy := fs.Bool("no-proxy", false, "skip 540p proxy")
		force := fs.Bool("force", false, "force recompute")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if fs.NArg() < 1 || *workdir == "" {
			return fmt.Errorf("usage: fansub prep <video> -w <workdir>")
		}
		res, err := media.RunPrep(fs.Arg(0), *workdir, *scdet, *noVocals, *noProxy, *force, 0.15)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "asr":
		fs := flag.NewFlagSet("asr", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		lang := fs.String("lang", "ko", "language")
		fs.StringVar(lang, "l", "ko", "language")
		backend := fs.String("backend", "qwen3-1.7b", "crispasr backend")
		maxLen := fs.Int("max-len", 44, "max cue length")
		threads := fs.Int("threads", 8, "threads")
		fs.IntVar(threads, "t", 8, "threads")
		force := fs.Bool("force", false, "force recompute")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" {
			return fmt.Errorf("usage: fansub asr -w <workdir>")
		}
		cues, err := media.RunASR(*workdir, *glossary, *lang, *backend, *maxLen, *threads, *force)
		if err != nil {
			return err
		}
		return printJSON(map[string]int{"cues": len(cues)}, false)

	case "ocr-bands":
		fs := flag.NewFlagSet("ocr-bands", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		cfgPath := fs.String("config", "", "bands yaml/json")
		fs.StringVar(cfgPath, "c", "", "bands yaml/json")
		workers := fs.Int("workers", 6, "crop workers")
		force := fs.Bool("force", false, "force recompute")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" || *cfgPath == "" {
			return fmt.Errorf("usage: fansub ocr-bands -w <workdir> -c <bands.yaml>")
		}
		res, err := media.RunOCRBands(*workdir, *cfgPath, *workers, *force)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "fuse":
		fs := flag.NewFlagSet("fuse", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		skipSheets := fs.Bool("skip-sheets", os.Getenv("FANSUB_SKIP_SHEETS") == "1", "skip unresolved 4x5 contact sheets")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" || *glossary == "" {
			return fmt.Errorf("usage: fansub fuse -w <workdir> -g <glossary.json>")
		}
		res, err := media.RunFuse(*workdir, *glossary, *skipSheets)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "research":
		fs := flag.NewFlagSet("research", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		model := fs.String("model", "", "LLM model")
		maxCands := fs.Int("max-candidates", 18, "max candidates")
		force := fs.Bool("force", false, "force recompute")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" || *glossary == "" {
			return fmt.Errorf("usage: fansub research -w <workdir> -g <glossary.json>")
		}
		res, err := pipeline.RunResearch(cfg, *workdir, *glossary, *model, *maxCands, *force)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "translate":
		fs := flag.NewFlagSet("translate", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		model := fs.String("model", "", "LLM model")
		workers := fs.Int("workers", 40, "concurrency")
		batchSize := fs.Int("batch-size", 45, "shard batch size")
		skipWeb := fs.Bool("skip-web-verify", false, "skip AnySearch")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" || *glossary == "" {
			return fmt.Errorf("usage: fansub translate -w <workdir> -g <glossary.json>")
		}
		res, err := pipeline.RunTranslate(cfg, *workdir, *glossary, *model, *workers, *batchSize, *skipWeb)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "build":
		fs := flag.NewFlagSet("build", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		outASS := fs.String("out", "", "output .ass")
		fs.StringVar(outASS, "o", "", "output .ass")
		mode := fs.String("mode", "auto", "auto|raw|cover|supplement")
		sourceSub := fs.String("source-sub", "auto", "auto|above|top|none")
		title := fs.String("title", "", "ASS title")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" || *glossary == "" || *outASS == "" {
			return fmt.Errorf("usage: fansub build -w <workdir> -g <glossary.json> -o <out.ass>")
		}
		if err := validateEnum("mode", *mode, "auto", "raw", "cover", "supplement"); err != nil {
			return err
		}
		if err := validateEnum("source-sub", *sourceSub, "auto", "above", "top", "none"); err != nil {
			return err
		}
		res, err := ass.RunBuild(*workdir, *glossary, *outASS, *mode, *sourceSub, *title)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "verify":
		fs := flag.NewFlagSet("verify", flag.ContinueOnError)
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		outdir := fs.String("outdir", "", "output render dir")
		fs.StringVar(outdir, "o", "", "output render dir")
		samples := fs.Int("samples", 8, "verification frame count")
		fs.IntVar(samples, "n", 8, "verification frame count")
		contactTS := fs.Float64("contact-ts", -1, "optional contact strip center ts")
		allowHangul := fs.Bool("allow-hangul", false, "allow Hangul on Chinese lines")
		reqSrc := fs.Bool("require-source-sub", false, "assert SourceSub coverage")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if fs.NArg() < 2 {
			return fmt.Errorf("usage: fansub verify <video> <ass_file> [flags]")
		}
		var ctsPtr *float64
		if *contactTS >= 0 {
			ctsPtr = contactTS
		}
		rep, err := ass.RunVerify(fs.Arg(0), fs.Arg(1), *glossary, *outdir, *samples, ctsPtr, *allowHangul, *reqSrc)
		if err != nil {
			return err
		}
		if err := printJSON(rep, true); err != nil {
			return err
		}
		if !rep.Passed {
			return fmt.Errorf("verification failed (overlaps=%d)", rep.SameLayerOverlaps)
		}
		return nil

	case "cloud":
		return runCloudCmd(cfg, rest)

	default:
		printTopUsage()
		return fmt.Errorf("unknown subcommand %q", cmd)
	}
}

func runCloudCmd(cfg config.Config, args []string) error {
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" {
		fmt.Println("usage: fansub cloud {status,sync-models,run-audio,run-translate,pipeline,stop}")
		if len(args) == 0 {
			return fmt.Errorf("missing cloud subcommand")
		}
		return nil
	}
	sub, rest := args[0], args[1:]
	switch sub {
	case "status":
		fs := flag.NewFlagSet("cloud status", flag.ContinueOnError)
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		rep, err := colab.Status(cfg)
		if err != nil {
			return err
		}
		return printJSON(rep, true)

	case "sync-models":
		fs := flag.NewFlagSet("cloud sync-models", flag.ContinueOnError)
		bucket := fs.String("bucket", "", "GCS bucket")
		prefix := fs.String("prefix", "fansub-cloud-cache", "GCS prefix")
		dryRun := fs.Bool("dry-run", false, "dry run")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		res, err := colab.SyncModels(cfg, *bucket, *prefix, *dryRun)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "run-audio":
		fs := flag.NewFlagSet("cloud run-audio", flag.ContinueOnError)
		workdir := fs.String("workdir", "", "workdir")
		fs.StringVar(workdir, "w", "", "workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		gpu := fs.String("gpu", "H100", "T4|L4|A100|G4|H100")
		lang := fs.String("lang", "en", "language")
		fs.StringVar(lang, "l", "en", "language")
		backend := fs.String("backend", "qwen3-1.7b", "crispasr backend")
		quant := fs.String("quant", "f16", "quantization")
		vocalModel := fs.String("vocal-model", "vocals_mel_band_roformer.ckpt", "vocal model")
		beamSize := fs.Int("beam-size", 0, "beam size")
		useVocalStem := fs.Bool("use-vocal-stem", false, "ASR on separated vocal stem")
		maxLen := fs.Int("max-len", 44, "max cue len")
		bucket := fs.String("bucket", "", "GCS bucket")
		session := fs.String("session", "", "explicit runtime name")
		maxRestarts := fs.Int("max-restarts", 3, "auto-restart retries")
		skipVocals := fs.Bool("skip-vocals", false, "skip vocal separation")
		skipASR := fs.Bool("skip-asr", false, "skip ASR")
		keep := fs.Bool("keep", false, "keep runtime alive")
		force := fs.Bool("force", false, "ignore cloud.done")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if *workdir == "" {
			return fmt.Errorf("usage: fansub cloud run-audio -w <workdir>")
		}
		*gpu = strings.ToUpper(strings.TrimSpace(*gpu))
		if err := validateEnum("gpu", *gpu, "T4", "L4", "A100", "G4", "H100"); err != nil {
			return err
		}
		res, err := colab.RunAudio(cfg, colab.AudioOpts{
			Workdir: *workdir, GPU: *gpu, Lang: *lang, Backend: *backend, Quant: *quant,
			VocalModel: *vocalModel, BeamSize: *beamSize, UseVocalStem: *useVocalStem,
			GlossaryPath: *glossary, MaxLen: *maxLen, Bucket: *bucket, SkipVocals: *skipVocals,
			SkipASR: *skipASR, Keep: *keep, Session: *session, MaxRestarts: *maxRestarts, Force: *force,
		})
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "run-translate":
		fs := flag.NewFlagSet("cloud run-translate", flag.ContinueOnError)
		var workdirs stringSlice
		fs.Var(&workdirs, "workdir", "episode workdir")
		fs.Var(&workdirs, "w", "episode workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		model := fs.String("model", "", "LLM model")
		workers := fs.Int("workers", 40, "workers")
		batchSize := fs.Int("batch-size", 45, "batch size")
		variant := fs.String("variant", "VARIANT_CPU", "VARIANT_CPU|VARIANT_GPU")
		gpu := fs.String("gpu", "H100", "GPU accelerator")
		session := fs.String("session", "", "explicit runtime")
		maxRestarts := fs.Int("max-restarts", 3, "max restarts")
		skipWeb := fs.Bool("skip-web-verify", false, "skip AnySearch")
		keep := fs.Bool("keep", false, "keep runtime")
		force := fs.Bool("force", false, "force")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if len(workdirs) == 0 || *glossary == "" {
			return fmt.Errorf("usage: fansub cloud run-translate -w <dir> -g <glossary.json>")
		}
		if err := validateEnum("variant", *variant, "VARIANT_CPU", "VARIANT_GPU"); err != nil {
			return err
		}
		*gpu = strings.ToUpper(strings.TrimSpace(*gpu))
		if err := validateEnum("gpu", *gpu, "T4", "L4", "A100", "G4", "H100"); err != nil {
			return err
		}
		res, err := colab.RunCloudTranslate(cfg, colab.TranslateOpts{
			Workdirs: workdirs, GlossaryPath: *glossary, Model: *model, Workers: *workers,
			BatchSize: *batchSize, SkipWebVerify: *skipWeb, Variant: *variant, GPU: *gpu,
			Session: *session, Keep: *keep, MaxRestarts: *maxRestarts, Force: *force,
		})
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "pipeline":
		fs := flag.NewFlagSet("cloud pipeline", flag.ContinueOnError)
		var workdirs stringSlice
		fs.Var(&workdirs, "workdir", "episode workdir")
		fs.Var(&workdirs, "w", "episode workdir")
		glossary := fs.String("glossary", "", "glossary.json")
		fs.StringVar(glossary, "g", "", "glossary.json")
		gpu := fs.String("gpu", "H100", "T4|L4|A100|G4|H100")
		lang := fs.String("lang", "en", "language")
		fs.StringVar(lang, "l", "en", "language")
		model := fs.String("model", "", "LLM model")
		workers := fs.Int("workers", 40, "workers")
		batchSize := fs.Int("batch-size", 45, "batch size")
		mode := fs.String("mode", "raw", "auto|raw|cover|supplement")
		maxRestarts := fs.Int("max-restarts", 3, "max restarts")
		skipWeb := fs.Bool("skip-web-verify", false, "skip AnySearch")
		keepWork := fs.Bool("keep-workdir", false, "keep local workdirs")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		if len(workdirs) == 0 || *glossary == "" {
			return fmt.Errorf("usage: fansub cloud pipeline -w <dir> -g <glossary.json>")
		}
		*gpu = strings.ToUpper(strings.TrimSpace(*gpu))
		if err := validateEnum("gpu", *gpu, "T4", "L4", "A100", "G4", "H100"); err != nil {
			return err
		}
		if err := validateEnum("mode", *mode, "auto", "raw", "cover", "supplement"); err != nil {
			return err
		}
		res, err := colab.RunPipeline(cfg, colab.PipelineOpts{
			Workdirs: workdirs, GlossaryPath: *glossary, GPU: *gpu, Lang: *lang,
			Model: *model, Workers: *workers, BatchSize: *batchSize, Mode: *mode,
			SkipWebVerify: *skipWeb, MaxRestarts: *maxRestarts, KeepWorkdir: *keepWork,
		})
		if err != nil {
			return err
		}
		return printJSON(res, true)

	case "stop":
		fs := flag.NewFlagSet("cloud stop", flag.ContinueOnError)
		session := fs.String("session", "", "runtime name")
		fs.StringVar(session, "s", "", "runtime name")
		stopAll := fs.Bool("all", false, "delete all active runtimes")
		if err := parseInterleaved(fs, rest); err != nil {
			return err
		}
		res, err := colab.Stop(cfg, *session, *stopAll)
		if err != nil {
			return err
		}
		return printJSON(res, true)

	default:
		return fmt.Errorf("unknown cloud subcommand %q", sub)
	}
}

func printTopUsage() {
	fmt.Print(`usage: fansub {config,doctor,run,prep,asr,ocr-bands,fuse,research,translate,build,verify,cloud}

subcommands:
  config {init,show}   Initialize or inspect portable configuration
  doctor               Inspect hardware, external binaries, keys, and resolved profile
  run <video>          One-command pipeline: video -> verified .ass
  prep <video>         Extract PTS-locked WAVs, keyframes, shots, and optional vocals/proxy
  asr                  Run CrispASR and parse cues with prompt-echo filtering
  ocr-bands            Run multi-band VideoSubFinder + crops + Vision/RapidOCR
  fuse                 Merge ASR, shots, chyrons, and unresolved 4x5 contact sheets
  research             Verify proper nouns and accepted translations via AnySearch
  translate            2-pass concurrent LLM translation with shard checkpoints
  build                Assemble zero-overlap ASS v4.00+ with auto/above/top/none SourceSub
  verify               Programmatic quality gates + libass rendered frame check
  cloud                Offload audio & 40-worker translation to Google Colab GPU/CPU
`)
}
