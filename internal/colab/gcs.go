package colab

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"time"
)

var gcsHTTP = &http.Client{Timeout: 600 * time.Second}

func gcsHeadSize(bucket, objName, token string) (int64, bool, error) {
	u := fmt.Sprintf("https://storage.googleapis.com/storage/v1/b/%s/o/%s", bucket, url.PathEscape(objName))
	req, err := http.NewRequest(http.MethodGet, u, nil)
	if err != nil {
		return 0, false, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := gcsHTTP.Do(req)
	if err != nil {
		return 0, false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == 404 {
		return 0, false, nil
	}
	if resp.StatusCode >= 400 {
		raw, _ := io.ReadAll(resp.Body)
		return 0, false, fmt.Errorf("GCS stat %s: HTTP %d (%s)", objName, resp.StatusCode, string(raw))
	}
	var meta struct {
		Size string `json:"size"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&meta); err != nil {
		return -1, true, nil
	}
	var sz int64 = -1
	_, _ = fmt.Sscanf(meta.Size, "%d", &sz)
	return sz, true, nil
}

func gcsUploadFile(bucket, objName, localPath, token string) error {
	f, err := os.Open(localPath)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	u := fmt.Sprintf("https://storage.googleapis.com/upload/storage/v1/b/%s/o?%s",
		bucket, url.Values{"uploadType": {"media"}, "name": {objName}}.Encode())
	req, err := http.NewRequest(http.MethodPost, u, f)
	if err != nil {
		return err
	}
	req.ContentLength = st.Size()
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/octet-stream")
	resp, err := gcsHTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		raw, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("GCS upload %s: HTTP %d (%s)", objName, resp.StatusCode, string(raw))
	}
	return nil
}
