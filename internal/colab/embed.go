package colab

import _ "embed"

//go:embed workers/cloud_worker.py
var embeddedCloudWorker []byte

//go:embed workers/translate_worker.py
var embeddedTranslateWorker []byte
