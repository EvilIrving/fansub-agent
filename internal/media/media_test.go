package media

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/EvilIrving/fansub-agent/internal/domain"
)

func TestHotwordContextAndPromptEcho(t *testing.T) {
	g := domain.Glossary{
		Cast:  []domain.CastMember{{Zh: "乔治·卡林", Source: "George Carlin", En: "George Carlin", Aliases: []string{"Carlin"}}},
		Terms: []domain.TermEntry{{Source: "HBO", Zh: "HBO"}, {Raw: "FCC", IsStr: true}},
	}
	ctx := BuildHotwordContext(g, "en")
	if ctx != "George Carlin, Carlin, HBO, FCC" {
		t.Fatalf("unexpected context: %q", ctx)
	}
	if !IsPromptEchoCue("George Carlin, HBO, FCC", "george carlin, carlin, hbo, fcc", []string{"george carlin", "carlin", "hbo", "fcc"}) {
		t.Fatalf("expected prompt echo to be filtered")
	}
	if IsPromptEchoCue("This is real dialogue about television.", "george carlin, carlin, hbo, fcc", []string{"george carlin", "carlin", "hbo", "fcc"}) {
		t.Fatalf("real dialogue falsely flagged as echo")
	}
}

func TestParseSRTAndVSFFractions(t *testing.T) {
	dir := t.TempDir()
	srt := "1\n00:00:01,250 --> 00:00:03,500\nGeorge Carlin\n\n2\n00:00:04.000 --> 00:00:05.500\nReal line here.\n"
	p := filepath.Join(dir, "test.srt")
	if err := os.WriteFile(p, []byte(srt), 0o644); err != nil {
		t.Fatal(err)
	}
	cues, err := ParseASROutputs(p, "", "George Carlin, HBO, Real")
	if err != nil {
		t.Fatal(err)
	}
	if len(cues) != 1 || cues[0].Text != "Real line here." {
		t.Fatalf("unexpected cues: %+v", cues)
	}

	frac := TopLeftBoxToVSFFractions([]int{192, 108, 1728, 972}, 1920, 1080)
	if frac["le"] != 0.1 || frac["re"] != 0.9 || frac["te"] != 0.9 || frac["be"] != 0.1 {
		t.Fatalf("unexpected fractions: %+v", frac)
	}
}

func TestFuseBannerSplitBadgeAndPropagation(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("FANSUB_SKIP_SHEETS", "1")
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "meta.json"), domain.Meta{Path: "/tmp/none.mp4", FPS: 30, Duration: 30})
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "shots.json"), []domain.Shot{{ShotID: 0, Start: 0, End: 10}, {ShotID: 1, Start: 10, End: 25}})
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "asr_cues.json"), []domain.ASRCue{
		{ID: 0, Start: 1.0, End: 2.5, Text: "Hello"},
		{ID: 1, Start: 3.0, End: 5.0, Text: "World"},
		{ID: 2, Start: 11.0, End: 13.0, Text: "Next"},
	})
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "ocr_sub.json"), []OCRCueOut{
		{
			Band: "sub", Role: "source_sub", Start: 0.9, End: 2.6, FullText: "장동민 | 안녕하세요",
			Lines: []OCRLineOut{{Text: "장동민 | 안녕하세요", Box: []float64{400, 900, 1500, 960}}},
		},
		{
			Band: "sub", Role: "source_sub", Start: 0.5, End: 9.0, FullText: "RULES BANNER",
			Lines: []OCRLineOut{{Text: "RULES BANNER", Box: []float64{200, 100, 1700, 160}}},
		},
	})
	gp := filepath.Join(dir, "glossary.json")
	_ = domain.WriteJSONAtomic(gp, domain.Glossary{
		Cast: []domain.CastMember{{Zh: "张东民", Source: "장동민", Ko: "장동민"}},
	})
	res, err := RunFuse(dir, gp, true)
	if err != nil {
		t.Fatal(err)
	}
	if res.SpeakerLocked != 2 || res.UnresolvedShots != 1 || res.GraphicsScreens != 1 {
		t.Fatalf("unexpected fuse result: %+v", res)
	}
}
