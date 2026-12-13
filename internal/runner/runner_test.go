package runner

import (
	"testing"

	"github.com/EvilIrving/fansub-agent/internal/config"
)

func TestDoctorReportMatchesContract(t *testing.T) {
	cfg := config.Default()
	rep, err := Doctor(cfg, "mac")
	if err != nil {
		t.Fatal(err)
	}
	if rep.ResolvedProfile != config.ProfileMac || !rep.IsDegraded {
		t.Fatalf("expected degraded mac profile, got %+v", rep)
	}
	if rep.AudioStrategy.VocalModel != "htdemucs.yaml" {
		t.Fatalf("unexpected local vocal model: %+v", rep.AudioStrategy)
	}
	if !rep.Hardware.HasEmbeddedWorkers {
		t.Fatal("expected HasEmbeddedWorkers=true")
	}
	if _, err := Doctor(cfg, "bogus"); err == nil {
		t.Fatal("expected invalid profile error from Doctor")
	}
}
