package main

import (
	"errors"
	"flag"
	"io"
	"reflect"
	"strings"
	"testing"
)

func TestParseInterleavedFlagsAndArgs(t *testing.T) {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	var workdirs stringSlice
	fs.Var(&workdirs, "w", "workdir")
	lang := fs.String("l", "en", "lang")
	mode := fs.String("mode", "raw", "mode")
	skipWeb := fs.Bool("skip-web-verify", false, "skip")
	force := fs.Bool("force", false, "force")

	in := []string{"ep1.mp4", "-w", "wd1", "--mode", "raw", "ep2.mp4", "-l", "ko", "-w", "wd2", "--skip-web-verify", "--force"}
	if err := parseInterleaved(fs, in); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(fs.Args(), []string{"ep1.mp4", "ep2.mp4"}) {
		t.Fatalf("unexpected args: %v", fs.Args())
	}
	if !reflect.DeepEqual([]string(workdirs), []string{"wd1", "wd2"}) {
		t.Fatalf("unexpected workdirs: %v", workdirs)
	}
	if *lang != "ko" || *mode != "raw" || !*skipWeb || !*force {
		t.Fatalf("unexpected flags: lang=%q mode=%q skipWeb=%v force=%v", *lang, *mode, *skipWeb, *force)
	}
}

func TestParseInterleavedHelpAfterPositionalAndSentinel(t *testing.T) {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	_ = fs.String("l", "en", "lang")
	err := parseInterleaved(fs, []string{"video.mp4", "-h"})
	if !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("expected flag.ErrHelp, got %v", err)
	}

	fs2 := flag.NewFlagSet("run", flag.ContinueOnError)
	_ = fs2.Bool("force", false, "force")
	if err := parseInterleaved(fs2, []string{"--force", "--", "-dash-file.mp4"}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(fs2.Args(), []string{"-dash-file.mp4"}) {
		t.Fatalf("expected literal arg after --, got %v", fs2.Args())
	}
}

func TestRunEnumValidationAndHelpExitSemantics(t *testing.T) {
	if err := run([]string{"build", "-w", "wd", "-g", "g.json", "-o", "o.ass", "--mode", "bogus"}); err == nil || !strings.Contains(err.Error(), "invalid --mode") {
		t.Fatalf("expected mode validation error, got %v", err)
	}
	if err := run([]string{"build", "-w", "wd", "-g", "g.json", "-o", "o.ass", "--source-sub", "bogus"}); err == nil || !strings.Contains(err.Error(), "invalid --source-sub") {
		t.Fatalf("expected source-sub validation error, got %v", err)
	}
	if err := run([]string{"cloud", "run-audio", "-w", "wd", "--gpu", "RTX4090"}); err == nil || !strings.Contains(err.Error(), "invalid --gpu") {
		t.Fatalf("expected gpu validation error, got %v", err)
	}
	if err := run([]string{"run", "-h"}); !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("expected flag.ErrHelp for run -h, got %v", err)
	}
	if err := run([]string{"config", "-h"}); err != nil {
		t.Fatalf("expected nil for config -h, got %v", err)
	}
}
