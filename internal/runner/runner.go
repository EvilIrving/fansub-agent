package runner

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/EvilIrving/fansub-agent/internal/ass"
	"github.com/EvilIrving/fansub-agent/internal/colab"
	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
	"github.com/EvilIrving/fansub-agent/internal/media"
	"github.com/EvilIrving/fansub-agent/internal/pipeline"
)

type DoctorReport struct {
	ConfigPath         string              `json:"config_path"`
	ConfigExists       bool                `json:"config_exists"`
	ResolvedProfile    config.Profile      `json:"resolved_profile"`
	IsDegraded         bool                `json:"is_degraded"`
	AudioStrategy      config.AudioProfile `json:"audio_strategy"`
	LLM                map[string]any      `json:"llm"`
	Search             map[string]any      `json:"search"`
	Colab              map[string]any      `json:"colab"`
	Hardware           config.Hardware     `json:"hardware"`
	ConfigRedacted     config.Config       `json:"config_redacted"`
}

func Doctor(cfg config.Config, requestedProfile string) (DoctorReport, error) {
	res, err := config.ResolveProfile(requestedProfile, cfg)
	if err != nil {
		return DoctorReport{}, err
	}
	cfgPath := config.ConfigPath()
	_, statErr := os.Stat(cfgPath)
	apiKey := config.ResolveLLMAPIKey(cfg)
	searchKey, _ := config.ResolveSearchConfig(cfg)
	redacted := config.Redact(cfg)
	return DoctorReport{
		ConfigPath:      cfgPath,
		ConfigExists:    statErr == nil,
		ResolvedProfile: res.ResolvedProfile,
		IsDegraded:      res.IsDegraded,
		AudioStrategy:   res.AudioStrategy,
		LLM: map[string]any{
			"base_url":           cfg.LLM.BaseURL,
			"model":              cfg.LLM.Model,
			"workers":            cfg.LLM.Workers,
			"api_key_configured": apiKey != "",
		},
		Search: map[string]any{
			"enabled":            cfg.Search.Enabled,
			"api_key_configured": searchKey != "",
		},
		Colab: map[string]any{
			"project":    cfg.Colab.Project,
			"gcs_bucket": cfg.Colab.GCSBucket,
			"gpu":        cfg.Colab.GPU,
		},
		Hardware:       res.Hardware,
		ConfigRedacted: redacted,
	}, nil
}

type RunOpts struct {
	Video         string
	Workdir       string
	GlossaryPath  string
	OutASS        string
	Profile       string
	Lang          string
	Mode          string
	SkipWebVerify bool
	Force         bool
	KeepWorkdir   bool
}

func RunEndToEnd(cfg config.Config, opts RunOpts) (map[string]any, error) {
	if opts.Lang == "" {
		opts.Lang = "en"
	}
	if opts.Mode == "" {
		opts.Mode = "raw"
	}
	switch opts.Mode {
	case "auto", "raw", "cover", "supplement":
	default:
		return nil, fmt.Errorf("invalid mode %q (expected auto|raw|cover|supplement)", opts.Mode)
	}
	res, err := config.ResolveProfile(opts.Profile, cfg)
	if err != nil {
		return nil, err
	}
	vid, err := filepath.Abs(opts.Video)
	if err != nil {
		return nil, err
	}
	if _, err := os.Stat(vid); err != nil {
		return nil, fmt.Errorf("video not found: %s", vid)
	}
	ext := filepath.Ext(vid)
	stem := strings.TrimSuffix(filepath.Base(vid), ext)

	wd := opts.Workdir
	if wd == "" {
		wd = filepath.Join(filepath.Dir(vid), "_sub_work", stem)
	} else {
		wd, _ = filepath.Abs(wd)
	}
	if err := os.MkdirAll(wd, 0o755); err != nil {
		return nil, err
	}

	outASS := opts.OutASS
	if outASS == "" {
		outASS = strings.TrimSuffix(vid, ext) + ".ass"
	} else {
		outASS, _ = filepath.Abs(outASS)
	}

	gp := opts.GlossaryPath
	if gp == "" {
		gp = filepath.Join(wd, "glossary.json")
	} else {
		gp, _ = filepath.Abs(gp)
	}
	if _, err := os.Stat(gp); err != nil {
		if err := domain.WriteJSONAtomic(gp, domain.Glossary{
			Title:          stem,
			Lang:           opts.Lang,
			Cast:           []domain.CastMember{},
			Terms:          []domain.TermEntry{},
			PostReplace:    domain.OrderedPairs{},
			ForbiddenTerms: []string{},
		}); err != nil {
			return nil, err
		}
	}

	if res.UseColab {
		if _, err := media.RunPrep(vid, wd, 12.0, true, opts.Mode == "raw", opts.Force, 0.15); err != nil {
			return nil, err
		}
		pipeRes, err := colab.RunPipeline(cfg, colab.PipelineOpts{
			Workdirs:      []string{wd},
			GlossaryPath:  gp,
			GPU:           cfg.Colab.GPU,
			Lang:          opts.Lang,
			Model:         cfg.LLM.Model,
			Workers:       cfg.LLM.Workers,
			BatchSize:     cfg.LLM.BatchSize,
			Mode:          opts.Mode,
			OutASS:        outASS,
			SkipWebVerify: opts.SkipWebVerify || !cfg.Search.Enabled,
			MaxRestarts:   cfg.Colab.MaxRestarts,
			KeepWorkdir:   opts.KeepWorkdir,
		})
		if err != nil {
			return nil, err
		}
		return map[string]any{"profile": res.ResolvedProfile, "ass": outASS, "pipeline": pipeRes}, nil
	}

	if _, err := media.RunPrep(vid, wd, 12.0, false, opts.Mode == "raw", opts.Force, 0.15); err != nil {
		return nil, err
	}
	if _, err := media.RunASR(wd, gp, opts.Lang, res.AudioStrategy.ASRBackend, 44, 8, opts.Force); err != nil {
		return nil, err
	}
	if _, err := media.RunFuse(wd, gp, true); err != nil {
		return nil, err
	}
	if _, err := pipeline.RunTranslate(cfg, wd, gp, cfg.LLM.Model, cfg.LLM.Workers, cfg.LLM.BatchSize, opts.SkipWebVerify || !cfg.Search.Enabled); err != nil {
		return nil, err
	}
	if _, err := ass.RunBuild(wd, gp, outASS, opts.Mode, "auto", stem); err != nil {
		return nil, err
	}
	ver, err := ass.RunVerify(vid, outASS, gp, filepath.Join(wd, "verify_renders"), 4, nil, false, false)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"profile": res.ResolvedProfile,
		"degraded": res.IsDegraded,
		"ass":      outASS,
		"passed":   ver.Passed,
		"overlaps": ver.SameLayerOverlaps,
	}, nil
}
