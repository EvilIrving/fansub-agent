package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/EvilIrving/fansub-agent/internal/config"
	"github.com/EvilIrving/fansub-agent/internal/domain"
	"github.com/EvilIrving/fansub-agent/internal/llm"
)

type TranslateResult struct {
	DialogueTranslated int `json:"dialogue_translated"`
	GraphicsTranslated int `json:"graphics_translated"`
}

type p1Item struct {
	ID          int    `json:"id"`
	SourceClean string `json:"source_clean"`
	SpeakerZh   string `json:"speaker_zh"`
	Zh          string `json:"zh"`
}

type p2Item struct {
	ID        int    `json:"id"`
	SpeakerZh string `json:"speaker_zh"`
	Zh        string `json:"zh"`
}

type p2Input struct {
	ID        int     `json:"id"`
	Start     float64 `json:"start"`
	End       float64 `json:"end"`
	Source    string  `json:"source"`
	SpeakerZh string  `json:"speaker_zh"`
	Zh        string  `json:"zh"`
}

func RunTranslate(cfg config.Config, workdir, glossaryPath, model string, workers, batchSize int, skipWebVerify bool) (TranslateResult, error) {
	wd := workdir
	if workers <= 0 {
		workers = cfg.LLM.Workers
		if workers <= 0 {
			workers = 40
		}
	}
	if batchSize <= 0 {
		batchSize = cfg.LLM.BatchSize
		if batchSize <= 0 {
			batchSize = 45
		}
	}

	g, err := domain.LoadGlossary(glossaryPath)
	if err != nil {
		return TranslateResult{}, err
	}

	vtPath := filepath.Join(wd, "verified_terms.json")
	if !skipWebVerify {
		if _, err := os.Stat(vtPath); err != nil {
			if _, err := RunResearch(cfg, wd, glossaryPath, model, 18, false); err != nil {
				return TranslateResult{}, err
			}
		}
	}
	var webVerified []domain.WebVerifiedEntry
	if vtRaw, err := os.ReadFile(vtPath); err == nil {
		var vtDoc domain.VerifiedTermsDoc
		if json.Unmarshal(vtRaw, &vtDoc) == nil {
			for _, it := range vtDoc.Items {
				if it.Status == "confirmed" && it.AcceptedZh != "" {
					sf := it.SourceFixed
					if sf == "" {
						sf = it.Term
					}
					webVerified = append(webVerified, domain.WebVerifiedEntry{
						Raw:            it.Term,
						VerifiedSource: sf,
						AcceptedZh:     it.AcceptedZh,
					})
				}
			}
		}
	}

	rawCues, err := os.ReadFile(filepath.Join(wd, "dialogue_unified.json"))
	if err != nil {
		return TranslateResult{}, fmt.Errorf("read dialogue_unified.json: %w", err)
	}
	var cues []domain.DialogueUnifiedCue
	if err := json.Unmarshal(rawCues, &cues); err != nil {
		return TranslateResult{}, err
	}
	if len(cues) == 0 {
		return TranslateResult{}, fmt.Errorf("dialogue_unified.json is empty")
	}

	shotHints := map[string]string{}
	if shRaw, err := os.ReadFile(filepath.Join(wd, "shot_vlm_map.json")); err == nil {
		_ = json.Unmarshal(shRaw, &shotHints)
	}

	batchDir := filepath.Join(wd, "batches")
	if err := os.MkdirAll(batchDir, 0o755); err != nil {
		return TranslateResult{}, err
	}

	castJSON, _ := json.Marshal(g.CastWhitelist())
	termsJSON, _ := json.Marshal(g.Terms)
	webJSON, _ := json.Marshal(webVerified)
	replaceJSON, _ := json.Marshal(g.PostReplace)

	var p1Shards [][]domain.DialogueUnifiedCue
	for off := 0; off < len(cues); off += batchSize {
		end := min(len(cues), off+batchSize)
		p1Shards = append(p1Shards, cues[off:end])
	}

	p1Out := make([][]p1Item, len(p1Shards))
	if err := runBounded(len(p1Shards), workers, func(idx int) error {
		cacheFile := filepath.Join(batchDir, fmt.Sprintf("p1_%03d.json", idx))
		res, err := translateP1Shard(cfg, cues, p1Shards[idx], cacheFile, g, castJSON, termsJSON, webJSON, shotHints, model)
		if err != nil {
			return err
		}
		p1Out[idx] = res
		return nil
	}); err != nil {
		return TranslateResult{}, err
	}

	p1Map := make(map[int]p1Item, len(cues))
	for _, sl := range p1Out {
		for _, it := range sl {
			p1Map[it.ID] = it
		}
	}

	var p2Inputs []p2Input
	for _, c := range cues {
		p := p1Map[c.ID]
		src := p.SourceClean
		if src == "" {
			src = c.Text
		}
		p2Inputs = append(p2Inputs, p2Input{
			ID:        c.ID,
			Start:     c.Start,
			End:       c.End,
			Source:    src,
			SpeakerZh: p.SpeakerZh,
			Zh:        p.Zh,
		})
	}

	var p2Shards [][]p2Input
	for off := 0; off < len(p2Inputs); off += batchSize {
		end := min(len(p2Inputs), off+batchSize)
		p2Shards = append(p2Shards, p2Inputs[off:end])
	}

	p2Out := make([][]p2Item, len(p2Shards))
	if err := runBounded(len(p2Shards), workers, func(idx int) error {
		cacheFile := filepath.Join(batchDir, fmt.Sprintf("p2_%03d.json", idx))
		res, err := translateP2Shard(cfg, p2Shards[idx], cacheFile, castJSON, webJSON, replaceJSON, model)
		if err != nil {
			return err
		}
		p2Out[idx] = res
		return nil
	}); err != nil {
		return TranslateResult{}, err
	}

	p2Map := make(map[int]p2Item, len(cues))
	for _, sl := range p2Out {
		for _, it := range sl {
			p2Map[it.ID] = it
		}
	}

	var finalCues []domain.DialogueFinalCue
	for _, inp := range p2Inputs {
		p2 := p2Map[inp.ID]
		spk := p2.SpeakerZh
		if spk == "" {
			spk = inp.SpeakerZh
		}
		zh := p2.Zh
		if zh == "" {
			zh = inp.Zh
		}
		finalCues = append(finalCues, domain.DialogueFinalCue{
			ID:        inp.ID,
			Start:     inp.Start,
			End:       inp.End,
			Source:    inp.Source,
			SpeakerZh: domain.ApplyPostReplace(spk, g),
			Zh:        domain.ApplyPostReplace(zh, g),
		})
	}
	sort.Slice(finalCues, func(i, j int) bool { return finalCues[i].ID < finalCues[j].ID })
	if err := domain.WriteJSONAtomic(filepath.Join(wd, "dialogue_final_zh.json"), finalCues); err != nil {
		return TranslateResult{}, err
	}

	gCount := 0
	gfxPath := filepath.Join(wd, "graphics_unified.json")
	if gfxRaw, err := os.ReadFile(gfxPath); err == nil {
		var gfx domain.GraphicsDoc
		if json.Unmarshal(gfxRaw, &gfx) == nil {
			if len(gfx.Screens) > 0 {
				type gfxIn struct {
					Idx    int    `json:"idx"`
					Source string `json:"source"`
				}
				var gPayload []gfxIn
				for i, s := range gfx.Screens {
					gPayload = append(gPayload, gfxIn{Idx: i, Source: s.Source})
				}
				gBytes, _ := json.Marshal(gPayload)
				gPrompt := fmt.Sprintf(`请将以下综艺画面花字/规则看板忠实简洁译为简体中文，严格遵循术语表与联网确认的公认译名，去掉句尾句号，仅输出 JSON 数组 [{"idx": 0, "zh": "..."}]：
术语表：%s
联网考据公认译名：%s
强制替换表：%s
条目：%s`, string(termsJSON), string(webJSON), string(replaceJSON), string(gBytes))
				rawG, err := llm.CallLLM(cfg, gPrompt, model, 240, nil, nil)
				if err != nil {
					return TranslateResult{}, err
				}
				arr, err := domain.ExtractJSONArray(rawG)
				if err != nil {
					return TranslateResult{}, err
				}
				byIdx := make(map[int]string)
				for _, rm := range arr {
					var it struct {
						Idx int    `json:"idx"`
						Zh  string `json:"zh"`
					}
					if json.Unmarshal(rm, &it) == nil {
						byIdx[it.Idx] = it.Zh
					}
				}
				for i := range gfx.Screens {
					if z, ok := byIdx[i]; ok {
						gfx.Screens[i].Zh = domain.ApplyPostReplace(z, g)
					}
				}
				gCount = len(gfx.Screens)
			}
			if err := domain.WriteJSONAtomic(filepath.Join(wd, "graphics_final_zh.json"), gfx); err != nil {
				return TranslateResult{}, err
			}
		}
	}

	return TranslateResult{DialogueTranslated: len(finalCues), GraphicsTranslated: gCount}, nil
}

func splitWithSuffix(cacheFile, side string) string {
	ext := filepath.Ext(cacheFile)
	base := strings.TrimSuffix(cacheFile, ext)
	return base + "." + side + ext
}

func translateP1Shard(
	cfg config.Config,
	allCues, shard []domain.DialogueUnifiedCue,
	cacheFile string,
	g domain.Glossary,
	castJSON, termsJSON, webJSON []byte,
	shotHints map[string]string,
	model string,
) ([]p1Item, error) {
	if raw, err := os.ReadFile(cacheFile); err == nil {
		var cached []p1Item
		if json.Unmarshal(raw, &cached) == nil && len(cached) == len(shard) {
			return cached, nil
		}
	}

	minID, maxID := shard[0].ID, shard[0].ID
	for _, c := range shard {
		if c.ID < minID {
			minID = c.ID
		}
		if c.ID > maxID {
			maxID = c.ID
		}
	}
	type ctxLine struct {
		ID   int    `json:"id"`
		Text string `json:"text"`
	}
	var ctxBefore, ctxAfter []ctxLine
	for _, c := range allCues {
		if c.ID >= minID-5 && c.ID < minID {
			ctxBefore = append(ctxBefore, ctxLine{ID: c.ID, Text: c.Text})
		} else if c.ID > maxID && c.ID <= maxID+5 {
			ctxAfter = append(ctxAfter, ctxLine{ID: c.ID, Text: c.Text})
		}
	}

	type cuePayload struct {
		ID            int                     `json:"id"`
		Start         float64                 `json:"start"`
		End           float64                 `json:"end"`
		Source        string                  `json:"source"`
		LockedSpeaker string                  `json:"locked_speaker"`
		VoiceTop3     []domain.VoiceCandidate `json:"voice_top3"`
		ShotHint      string                  `json:"shot_hint"`
	}
	payload := make([]cuePayload, 0, len(shard))
	idSet := make(map[int]domain.DialogueUnifiedCue, len(shard))
	for _, c := range shard {
		idSet[c.ID] = c
		vt := c.VoiceTop5
		if len(vt) > 3 {
			vt = vt[:3]
		} else if vt == nil {
			vt = []domain.VoiceCandidate{}
		}
		payload = append(payload, cuePayload{
			ID:            c.ID,
			Start:         c.Start,
			End:           c.End,
			Source:        c.Text,
			LockedSpeaker: c.SpeakerZh,
			VoiceTop3:     vt,
			ShotHint:      shotHints[strconv.Itoa(c.ShotID)],
		})
	}

	beforeJSON, _ := json.Marshal(ctxBefore)
	payloadJSON, _ := json.Marshal(payload)
	afterJSON, _ := json.Marshal(ctxAfter)

	prompt := fmt.Sprintf(`你是资深综艺/纪录片字幕组主译与听译校对。请对 target_cues 完成：
1. 结合角色表、剧情术语与联网考据先修正源文本中的 ASR 同音误听词与大小写标点，输出修正后的干净原文 `+"`source_clean`"+`；
2. 为每一行确定唯一规范中文讲话人 `+"`speaker_zh`"+`（只能取自合法讲话人白名单；双人同句用 `+"`甲 / 乙`"+`；若 locked_speaker 非空则优先保留）；
3. 忠实翻译为自然口语简体中文 `+"`zh`"+`，不删句、不合并行号、句尾不加句号 `+"`。`"+`，正文内不重复写讲话人名字。

合法讲话人白名单：%s
术语表与背景：%s
联网考据确认的公认译名与误听修正：%s
前文参考：%s
待译 target_cues（共 %d 条，返回的 JSON 数组必须逐条包含相同 id）：
%s
后文参考：%s

仅输出严格 JSON 数组：[{"id": 0, "source_clean": "...", "speaker_zh": "...", "zh": "..."}]`,
		string(castJSON), string(termsJSON), string(webJSON), string(beforeJSON), len(payload), string(payloadJSON), string(afterJSON))

	raw, callErr := llm.CallLLM(cfg, prompt, model, 240, nil, nil)
	if callErr == nil {
		if arr, arrErr := domain.ExtractJSONArray(raw); arrErr == nil {
			byID := make(map[int]p1Item, len(arr))
			for _, rm := range arr {
				var it p1Item
				if json.Unmarshal(rm, &it) == nil {
					byID[it.ID] = it
				}
			}
			if len(byID) == len(shard) {
				allMatch := true
				for id := range idSet {
					if _, ok := byID[id]; !ok {
						allMatch = false
						break
					}
				}
				if allMatch {
					out := make([]p1Item, 0, len(shard))
					for _, c := range shard {
						it := byID[c.ID]
						sc := strings.TrimSpace(it.SourceClean)
						if sc == "" {
							sc = strings.TrimSpace(c.Text)
						}
						spk := strings.TrimSpace(c.SpeakerZh)
						if spk == "" {
							spk = strings.TrimSpace(it.SpeakerZh)
						}
						if spk == "" {
							spk = "众人"
						}
						out = append(out, p1Item{
							ID:          c.ID,
							SourceClean: sc,
							SpeakerZh:   spk,
							Zh:          domain.ApplyPostReplace(it.Zh, g),
						})
					}
					if err := domain.WriteJSONAtomic(cacheFile, out); err != nil {
						return nil, err
					}
					return out, nil
				}
			}
			callErr = fmt.Errorf("ID mismatch: got %d vs %d", len(byID), len(shard))
		} else {
			callErr = arrErr
		}
	}

	if len(shard) <= 1 {
		return nil, callErr
	}
	mid := len(shard) / 2
	left, err := translateP1Shard(cfg, allCues, shard[:mid], splitWithSuffix(cacheFile, "L"), g, castJSON, termsJSON, webJSON, shotHints, model)
	if err != nil {
		return nil, err
	}
	right, err := translateP1Shard(cfg, allCues, shard[mid:], splitWithSuffix(cacheFile, "R"), g, castJSON, termsJSON, webJSON, shotHints, model)
	if err != nil {
		return nil, err
	}
	merged := append(left, right...)
	if err := domain.WriteJSONAtomic(cacheFile, merged); err != nil {
		return nil, err
	}
	return merged, nil
}

func translateP2Shard(
	cfg config.Config,
	shard []p2Input,
	cacheFile string,
	castJSON, webJSON, replaceJSON []byte,
	model string,
) ([]p2Item, error) {
	if raw, err := os.ReadFile(cacheFile); err == nil {
		var cached []p2Item
		if json.Unmarshal(raw, &cached) == nil && len(cached) == len(shard) {
			return cached, nil
		}
	}

	shardJSON, _ := json.Marshal(shard)
	prompt := fmt.Sprintf(`你是字幕组终审校对。请逐条审校以下初译字幕：
1. 消除生硬翻译腔，改成符合人物语气的自然中文口语，单行简练易读，句尾去掉句号 `+"`。`"+`；
2. 严格对齐术语表与角色译名，`+"`speaker_zh`"+` 必须在白名单内，且 `+"`zh`"+` 正文开头严禁重复携带讲话人前缀；
3. 行数与 `+"`id`"+` 必须 100%% 一一对应，禁止漏行或合并。

合法讲话人白名单：%s
联网考据确认的公认译名与误听修正：%s
强制替换表：%s
待审条目：
%s

仅输出严格 JSON 数组：[{"id": 0, "speaker_zh": "...", "zh": "..."}]`,
		string(castJSON), string(webJSON), string(replaceJSON), string(shardJSON))

	raw, callErr := llm.CallLLM(cfg, prompt, model, 240, nil, nil)
	if callErr == nil {
		if arr, arrErr := domain.ExtractJSONArray(raw); arrErr == nil {
			byID := make(map[int]p2Item, len(arr))
			for _, rm := range arr {
				var it p2Item
				if json.Unmarshal(rm, &it) == nil {
					byID[it.ID] = it
				}
			}
			if len(byID) == len(shard) {
				out := make([]p2Item, 0, len(shard))
				ok := true
				for _, c := range shard {
					it, exists := byID[c.ID]
					if !exists {
						ok = false
						break
					}
					spk := strings.TrimSpace(it.SpeakerZh)
					if spk == "" {
						spk = strings.TrimSpace(c.SpeakerZh)
					}
					out = append(out, p2Item{ID: c.ID, SpeakerZh: spk, Zh: strings.TrimSpace(it.Zh)})
				}
				if ok {
					if err := domain.WriteJSONAtomic(cacheFile, out); err != nil {
						return nil, err
					}
					return out, nil
				}
			}
			callErr = fmt.Errorf("ID mismatch in pass2 shard")
		} else {
			callErr = arrErr
		}
	}

	if len(shard) <= 1 {
		return nil, callErr
	}
	mid := len(shard) / 2
	left, err := translateP2Shard(cfg, shard[:mid], splitWithSuffix(cacheFile, "L"), castJSON, webJSON, replaceJSON, model)
	if err != nil {
		return nil, err
	}
	right, err := translateP2Shard(cfg, shard[mid:], splitWithSuffix(cacheFile, "R"), castJSON, webJSON, replaceJSON, model)
	if err != nil {
		return nil, err
	}
	merged := append(left, right...)
	if err := domain.WriteJSONAtomic(cacheFile, merged); err != nil {
		return nil, err
	}
	return merged, nil
}

func runBounded(n, workers int, fn func(idx int) error) error {
	if n == 0 {
		return nil
	}
	if workers < 1 {
		workers = 1
	}
	sem := make(chan struct{}, workers)
	errs := make(chan error, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if err := fn(idx); err != nil {
				errs <- err
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}
