package ass

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/EvilIrving/fansub-agent/internal/domain"
)

func TestTimeRoundingAndOverlaps(t *testing.T) {
	if got := FormatTime(1235); got != "0:00:01.24" {
		t.Fatalf("expected 0:00:01.24, got %s", got)
	}
	if got := FormatTime(995); got != "0:00:01.00" {
		t.Fatalf("expected 0:00:01.00, got %s", got)
	}
	doc := NewDocument("test")
	doc.Events = []Event{
		{Layer: 2, StartMS: 1000, EndMS: 2050, StartRaw: "0:00:01.00", EndRaw: "0:00:02.05", Style: "Dialogue", Text: "a"},
		{Layer: 2, StartMS: 2010, EndMS: 2020, StartRaw: "0:00:02.01", EndRaw: "0:00:02.02", Style: "Dialogue", Text: "b"},
		{Layer: 6, StartMS: 1000, EndMS: 2500, StartRaw: "0:00:01.00", EndRaw: "0:00:02.50", Style: "SourceSubAbove", Text: "x"},
	}
	doc.SnapToFrames(30.0)
	doc.SweepAndClampOverlaps(30.0)
	if ov := doc.CheckOverlaps(true, 0); len(ov) != 0 {
		t.Fatalf("expected 0 overlaps after sweep, got %+v", ov)
	}
	if ovAll := doc.CheckOverlaps(false, 0); len(ovAll) == 0 {
		t.Fatalf("expected cross-layer overlap when layerStrict=false")
	}
}

func TestBuildAutoSourceSubModes(t *testing.T) {
	dir := t.TempDir()
	meta := domain.Meta{Path: "/tmp/nonexistent.mp4", Width: 1920, Height: 1080, FPS: 30, Duration: 60}
	if err := domain.WriteJSONAtomic(filepath.Join(dir, "meta.json"), meta); err != nil {
		t.Fatal(err)
	}
	hasBurned := false
	g := domain.Glossary{
		Title:                "Test",
		HasBurnedInSourceSub: &hasBurned,
		Cast:                 []domain.CastMember{{Zh: "张三", ColorASS: "&H8CE4FF&"}},
	}
	gp := filepath.Join(dir, "glossary.json")
	if err := domain.WriteJSONAtomic(gp, g); err != nil {
		t.Fatal(err)
	}
	dlgs := []domain.DialogueFinalCue{
		{ID: 0, Start: 1.0, End: 3.0, Source: "Hello world.", SpeakerZh: "张三", Zh: "你好世界"},
	}
	if err := domain.WriteJSONAtomic(filepath.Join(dir, "dialogue_final_zh.json"), dlgs); err != nil {
		t.Fatal(err)
	}
	outASS := filepath.Join(dir, "out.ass")
	res, err := RunBuild(dir, gp, outASS, "raw", "auto", "Test")
	if err != nil {
		t.Fatal(err)
	}
	if res.SourceSub != "above" || res.SourceSubEvents != 1 || res.Overlaps != 0 || res.Errors != 0 {
		t.Fatalf("unexpected build result: %+v", res)
	}
	rep, err := RunVerify("/tmp/nonexistent.mp4", outASS, gp, "", 0, nil, false, true)
	if err != nil || !rep.Passed {
		t.Fatalf("verify failed: %+v err=%v", rep, err)
	}

	burned := true
	g.HasBurnedInSourceSub = &burned
	if err := domain.WriteJSONAtomic(gp, g); err != nil {
		t.Fatal(err)
	}
	res2, err := RunBuild(dir, gp, outASS, "raw", "auto", "Test")
	if err != nil {
		t.Fatal(err)
	}
	if res2.SourceSub != "none" || res2.SourceSubEvents != 0 {
		t.Fatalf("expected suppressed SourceSub when burned-in=true, got %+v", res2)
	}
}

func TestVerifyParityOnRealCarlinBaseline(t *testing.T) {
	assPath := os.Getenv("FANSUB_PARITY_ASS")
	vidPath := os.Getenv("FANSUB_PARITY_VIDEO")
	basePath := os.Getenv("FANSUB_PARITY_BASELINE")
	if assPath == "" || vidPath == "" || basePath == "" {
		t.Skip("optional FANSUB_PARITY_{ASS,VIDEO,BASELINE} env vars not set")
	}
	baseBytes, err := os.ReadFile(basePath)
	if err != nil {
		t.Skip("baseline snapshot not present")
	}
	var want VerifyReport
	if err := json.Unmarshal(baseBytes, &want); err != nil {
		t.Fatal(err)
	}
	got, err := RunVerify(vidPath, assPath, "", "", 0, nil, false, true)
	if err != nil {
		t.Fatal(err)
	}
	if got.Passed != want.Passed || got.TotalEvents != want.TotalEvents ||
		got.DialogueEvents != want.DialogueEvents || got.SourceSubEvents != want.SourceSubEvents ||
		got.SpeakerTagged != want.SpeakerTagged || got.SameLayerOverlaps != want.SameLayerOverlaps ||
		got.HangulLeaks != want.HangulLeaks || strings.Join(got.UniqueSpeakers, ",") != strings.Join(want.UniqueSpeakers, ",") {
		t.Fatalf("baseline mismatch:\ngot:  %+v\nwant: %+v", got, want)
	}
}

func TestBuildAndVerifyEndToEndFixture(t *testing.T) {
	dir := t.TempDir()
	meta := domain.Meta{Path: "/tmp/nonexistent.mp4", Width: 1920, Height: 1080, FPS: 29.97, Duration: 60}
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "meta.json"), meta)
	hasBurned := false
	g := domain.Glossary{
		Title:                "Parity Fixture",
		HasBurnedInSourceSub: &hasBurned,
		Cast: []domain.CastMember{
			{Zh: "甲", ColorASS: "&H8CE4FF&"},
			{Zh: "乙", ColorASS: "&HFFC888&"},
		},
		ForbiddenTerms: []string{"禁用词"},
	}
	gp := filepath.Join(dir, "glossary.json")
	_ = domain.WriteJSONAtomic(gp, g)
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "dialogue_final_zh.json"), []domain.DialogueFinalCue{
		{ID: 0, Start: 1.0, End: 2.5, Source: "First line", SpeakerZh: "甲", Zh: "第一句"},
		{ID: 1, Start: 2.6, End: 4.2, Source: "Yes - No", SpeakerZh: "甲 / 乙", Zh: "好 - 不行"},
	})
	_ = domain.WriteJSONAtomic(filepath.Join(dir, "graphics_final_zh.json"), domain.GraphicsDoc{
		Screens: []domain.ScreenItem{{Band: "lower", Start: 2.55, End: 4.5, Source: "CARD", Box: []float64{200, 860, 1700, 920}, Zh: "规则卡"}},
	})

	outASS := filepath.Join(dir, "fixture.ass")
	res, err := RunBuild(dir, gp, outASS, "raw", "auto", "Parity Fixture")
	if err != nil {
		t.Fatal(err)
	}
	if res.SourceSub != "above" || res.TotalEvents != 5 || res.Overlaps != 0 || res.Errors != 0 {
		t.Fatalf("unexpected fixture build: %+v", res)
	}
	raw, _ := os.ReadFile(outASS)
	txt := string(raw)
	if !strings.Contains(txt, "SourceSubAbove,甲") || !strings.Contains(txt, "SourceSubTop,甲 / 乙") {
		t.Fatalf("expected SourceSubAbove + promoted SourceSubTop in:\n%s", txt)
	}
	rep, err := RunVerify("/tmp/nonexistent.mp4", outASS, gp, "", 0, nil, false, true)
	if err != nil || !rep.Passed {
		t.Fatalf("fixture verify failed: %+v err=%v", rep, err)
	}
}
