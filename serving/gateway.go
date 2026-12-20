// Phase 3 Starter: Go HTTP Gateway in front of the Python GPU Inference Worker.
// Run:
//   1) python serving/worker.py
//   2) go run serving/gateway.go
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"time"
)

type inferRequest struct {
	BatchSize int `json:"batch_size"`
}

func main() {
	client := &http.Client{Timeout: 5 * time.Second}

	http.HandleFunc("/infer", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "use POST", http.StatusMethodNotAllowed)
			return
		}
		var req inferRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.BatchSize <= 0 {
			req.BatchSize = 1
		}

		payload, _ := json.Marshal(req)
		start := time.Now()
		resp, err := client.Post("http://127.0.0.1:8001/infer", "application/json", bytes.NewReader(payload))
		if err != nil {
			http.Error(w, fmt.Sprintf("worker error: %v", err), http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()

		body, _ := io.ReadAll(resp.Body)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Gateway-Elapsed-Ms", fmt.Sprintf("%.2f", float64(time.Since(start).Microseconds())/1000.0))
		w.Write(body)
	})

	log.Println("Go inference gateway listening on http://127.0.0.1:8080 -> forwarding to :8001")
	log.Fatal(http.ListenAndServe(":8080", nil))
}
