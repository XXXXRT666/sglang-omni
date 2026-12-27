// voxt-asr-compare measures Voxt's speech models on this computer's GPU with
// both of its engines, MLX and ExecuTorch: it downloads the models, plays the
// recordings beside it to them as a dictation, faster than real time, and
// prints how long the text takes after the speaker stops.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/hehehai/actnowkit/hfhub"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
)

const sampleRate = 16000

// longSeconds: a longer recording is reported apart from the others.
const longSeconds = 100

type clip struct {
	File      string  `json:"file_name"`
	Seconds   float64 `json:"duration"`
	Reference string  `json:"reference"`
	Language  string  `json:"language"` // en, zh or mixed
	pcm       []byte
}

// measured is one clip's result, a line of the results file.
type measured struct {
	Model   string  `json:"model"`
	Engine  string  `json:"engine"`
	Test    string  `json:"test"`
	Clip    string  `json:"clip"`
	Seconds float64 `json:"seconds"`
	MS      float64 `json:"ms"`
	Text    string  `json:"text"`
	score   eval.Score
}

func main() {
	log.SetFlags(log.Ltime)
	exe, err := os.Executable()
	if err != nil {
		log.Fatal(err)
	}
	home := filepath.Dir(exe)
	names := flag.String("models", "whisper,parakeet,sensevoice,cohere,nemotron", "the models to measure; there are also qwen-0.6b, qwen-1.7b and moss")
	engines := flag.String("engines", "executorch,mlx", "the engines to measure")
	speed := flag.Float64("speed", 8, "how many times faster than real time the recordings are played")
	data := flag.String("data", home, "the folder for the models (about 17 GB) and the results")
	flag.Parse()

	// Everything this program writes is in one folder, MLX's compiled kernels
	// included.
	_ = os.Setenv("MLX_PTX_CACHE_DIR", filepath.Join(*data, "mlx-kernels"))
	clips, err := loadClips(filepath.Join(home, "clips"))
	if err != nil {
		log.Fatal(err)
	}
	report := &bytes.Buffer{}
	fmt.Fprintf(report, "%s, %s, build %s, recordings played at %gx\n\n", gpuNames(), runtime.GOOS, revision(), *speed)
	fmt.Fprintf(report, "| Model | Engine | First start | Stop to text: mean / median / max | Recordings over %d s | Recognized at once: mean | Errors | GPU memory |\n|---|---|---|---|---|---|---|---|\n", longSeconds)
	var results []measured
	ids := map[string]string{
		"qwen-0.6b": models.ASRFast, "qwen-1.7b": models.ASRAccurate, "moss": models.ASRMoss,
		"whisper": models.ASRWhisperTurbo, "parakeet": models.ASRParakeet, "sensevoice": models.ASRSenseVoice, "cohere": models.ASRCohere, "nemotron": models.ASRNemotron,
	}
	for _, name := range strings.Split(*names, ",") {
		id, ok := ids[strings.TrimSpace(name)]
		if !ok {
			log.Fatalf("no model %q", name)
		}
		for _, engine := range strings.Split(*engines, ",") {
			spoken := clips
			if id == models.ASRParakeet { // it has no Chinese
				spoken = slices.DeleteFunc(slices.Clone(clips), func(c clip) bool { return c.Language != "en" })
			}
			row, rows, err := measure(home, *data, id, strings.TrimSpace(engine), spoken, *speed)
			if err != nil {
				log.Printf("%s on %s failed: %v", name, engine, err)
				row = fmt.Sprintf("| %s | %s | failed: %s |", name, engine, strings.ReplaceAll(err.Error(), "|", "/"))
			}
			fmt.Fprintln(report, row)
			results = append(results, rows...)
		}
	}
	fmt.Println()
	fmt.Print(report.String())
	base := filepath.Join(*data, "results-"+time.Now().Format("20060102-150405"))
	lines := &bytes.Buffer{}
	enc := json.NewEncoder(lines)
	enc.SetEscapeHTML(false)
	for _, r := range results {
		_ = enc.Encode(r)
	}
	if err := os.WriteFile(base+".md", report.Bytes(), 0o644); err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(base+".jsonl", lines.Bytes(), 0o644); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nPlease paste the table into the pull request. It is also in %s.md, each recording's result in %s.jsonl.\n", base, base)
}

// measure runs one model on one engine and returns its row of the table.
func measure(home, data, id, engine string, clips []clip, speed float64) (string, []measured, error) {
	ctx := context.Background()
	m, _ := models.Lookup(id)
	// The ExecuTorch servers are found from this path; it need not exist.
	binary := filepath.Join(home, omni.ServerBinary)
	if engine == "mlx" {
		m, _ = models.Lookup(id + ".mlx")
		binary = filepath.Join(home, "mlx", omni.ServerBinary)
		if runtime.GOOS == "windows" {
			binary += ".exe"
		}
	} else if engine != "executorch" {
		return "", nil, fmt.Errorf("no engine %q", engine)
	}
	dir, err := download(ctx, data, m)
	if err != nil {
		return "", nil, err
	}
	if id == models.ASRWhisperTurbo && engine == "mlx" {
		if dir, err = withTokenizer(ctx, data, dir); err != nil {
			return "", nil, err
		}
	}
	silero, _ := models.Lookup(models.VADSilero)
	vadDir, err := download(ctx, data, silero)
	if err != nil {
		return "", nil, err
	}
	draft := ""
	if m.Draft != "" {
		d, _ := models.Lookup(m.Draft)
		if draft, err = download(ctx, data, d); err != nil {
			return "", nil, err
		}
	}
	servers, err := os.OpenFile(filepath.Join(data, "servers.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return "", nil, err
	}
	defer servers.Close()
	before := gpuMemory()
	rt := omni.NewRuntime(omni.Config{Binary: binary, Log: func(level, msg string) {
		fmt.Fprintln(servers, time.Now().Format("15:04:05.000"), engine, id, level, msg)
	}})
	defer rt.Close()
	a, err := omni.NewASR(rt, id, dir)
	if err != nil {
		return "", nil, err
	}
	v, err := omni.NewVAD(rt, vadDir)
	if err != nil {
		return "", nil, err
	}
	a = a.WithDraft(draft).WithVAD(v)
	title := strings.TrimSuffix(m.Name, " MLX")
	log.Printf("%s on %s: starting", title, engine)
	if engine == "mlx" {
		log.Print("  MLX compiles its kernels the first time, which can take minutes")
	}
	start := time.Now()
	if err := a.Load(ctx); err != nil {
		return "", nil, err
	}
	loaded := time.Since(start)

	// Note (XXXXRT): the first dictations do not count, because MLX compiles some kernels only when they are needed. Speech detection starts in the background and takes longest, and only a long recording needs it with every model, so wait for its first answer and then play a long one, too.
	if _, err := v.Speech(ctx, clips[0].pcm, sampleRate); err != nil {
		return "", nil, err
	}
	warmup := clips[:2:2]
	if i := slices.IndexFunc(clips, func(c clip) bool { return c.Seconds > longSeconds }); i >= 0 {
		warmup = append(warmup, clips[i])
	}
	for _, c := range warmup {
		if _, _, err := dictate(ctx, a, c, id, speed); err != nil {
			return "", nil, err
		}
	}
	var out []measured
	add := func(test string, c clip, ms float64, text string) {
		out = append(out, measured{Model: title, Engine: engine, Test: test, Clip: c.File, Seconds: c.Seconds, MS: ms, Text: text, score: eval.Compare(c.Reference, text)})
	}
	for i, c := range clips {
		text, took, err := dictate(ctx, a, c, id, speed)
		if err != nil {
			return "", out, fmt.Errorf("%s: %w", c.File, err)
		}
		add("dictation", c, took, text)
		log.Printf("%s on %s: dictation %d of %d, %.0f s long, text %.0f ms after stop", title, engine, i+1, len(clips), c.Seconds, took)
	}
	for _, c := range clips {
		if c.Seconds > longSeconds {
			continue
		}
		start := time.Now()
		res, err := a.Transcribe(ctx, asr.FileRequest{Audio: c.pcm, Format: "pcm", SampleRate: sampleRate, Lang: hint(id, c)})
		if err != nil {
			return "", out, fmt.Errorf("%s: %w", c.File, err)
		}
		add("at once", c, float64(time.Since(start).Microseconds())/1000, res.Text)
	}
	memory := "?"
	if before >= 0 {
		memory = fmt.Sprintf("%d MiB", gpuMemory()-before)
	}

	var short, long, once []float64
	var score eval.Score
	for _, r := range out {
		switch {
		case r.Test == "at once":
			once = append(once, r.MS)
		case r.Seconds > longSeconds:
			long = append(long, r.MS)
			score = score.Add(r.score)
		default:
			short = append(short, r.MS)
			score = score.Add(r.score)
		}
	}
	longs := "–"
	if len(long) > 0 {
		longs = strings.Trim(strings.ReplaceAll(fmt.Sprintf("%.0f", long), " ", " / "), "[]") + " ms"
	}
	slices.Sort(short)
	return fmt.Sprintf("| %s | %s | %.1f s | %.1f / %.1f / %.0f ms | %s | %.1f ms | %.2f%% | %s |", title, engine, loaded.Seconds(),
		mean(short), median(short), short[len(short)-1], longs, mean(once), 100*score.Rate(), memory), out, nil
}

// hint is the language to name to model id: Cohere Transcribe does not detect
// it, the others do.
func hint(id string, c clip) string {
	switch {
	case id != models.ASRCohere:
		return ""
	case c.Language == "mixed":
		return "zh"
	default:
		return c.Language
	}
}

// withTokenizer is a folder with the files of dir, Whisper's MLX weights, and of
// the tokenizer that they lack.
func withTokenizer(ctx context.Context, data, dir string) (string, error) {
	m, _ := models.Lookup(models.AuxWhisperLarge)
	tokenizer, err := download(ctx, data, m)
	if err != nil {
		return "", err
	}
	out := filepath.Join(data, "whisper-mlx")
	if err := os.MkdirAll(out, 0o755); err != nil {
		return "", err
	}
	for _, from := range []string{dir, tokenizer} {
		files, err := os.ReadDir(from)
		if err != nil {
			return "", err
		}
		for _, f := range files {
			file, err := filepath.EvalSymlinks(filepath.Join(from, f.Name()))
			if err != nil {
				return "", err
			}
			if err := os.Link(file, filepath.Join(out, f.Name())); err != nil && !os.IsExist(err) {
				return "", err
			}
		}
	}
	return out, nil
}

// dictate plays c to a, model id, as a recording and returns the final text and
// the milliseconds it took after the recording stopped.
func dictate(ctx context.Context, a *omni.ASR, c clip, id string, speed float64) (string, float64, error) {
	pcm := c.pcm
	session, err := a.Open(ctx, asr.StreamRequest{SampleRate: sampleRate, Lang: hint(id, c)})
	if err != nil {
		return "", 0, err
	}
	type final struct {
		text string
		at   time.Time
		err  error
	}
	finals := make(chan final, 1)
	go func() {
		var f final
		for ev := range session.Events() {
			switch ev.Kind {
			case asr.EventFinal:
				f.text, f.at = ev.Text, time.Now()
			case asr.EventError:
				f.err = ev.Err
			}
		}
		finals <- f
	}()
	const step = sampleRate / 10 * 2 // a tenth of a second
	began := time.Now()
	for at := 0; at < len(pcm); at += step {
		end := min(at+step, len(pcm))
		time.Sleep(time.Until(began.Add(time.Duration(float64(end) / 2 / sampleRate / speed * float64(time.Second)))))
		if err := session.Send(pcm[at:end]); err != nil {
			return "", 0, err
		}
	}
	stop := time.Now()
	if err := session.Finish(); err != nil {
		return "", 0, err
	}
	f := <-finals
	if f.err != nil {
		return "", 0, f.err
	}
	return f.text, float64(f.at.Sub(stop).Microseconds()) / 1000, nil
}

// download returns m's folder, downloading what is missing.
func download(ctx context.Context, data string, m models.Model) (string, error) {
	hub := filepath.Join(data, "models")
	entry := m.Entry("")
	client := hfhub.New(hfhub.Options{CacheDir: hub, UserAgent: "voxt-asr-compare"})
	last := time.Time{}
	local, err := client.Status(ctx, entry)
	if err != nil {
		return "", err
	}
	if local.State != hfhub.Downloaded {
		log.Printf("downloading %s from %s, %.1f GB", m.Name, m.Repo, float64(m.Size())/1e9)
		err := client.Download(ctx, entry, func(p hfhub.Progress) {
			if time.Since(last) > 5*time.Second && p.TotalBytes > 0 {
				last = time.Now()
				log.Printf("  %d%%", 100*p.Bytes/p.TotalBytes)
			}
		})
		if err != nil {
			return "", fmt.Errorf("downloading %s: %w", m.Repo, err)
		}
		if local, err = client.Status(ctx, entry); err != nil {
			return "", err
		}
	}
	return local.Snapshot, nil
}

func loadClips(dir string) ([]clip, error) {
	list, err := os.ReadFile(filepath.Join(dir, "clips.jsonl"))
	if err != nil {
		return nil, err
	}
	var clips []clip
	for dec := json.NewDecoder(bytes.NewReader(list)); ; {
		var c clip
		if err := dec.Decode(&c); err == io.EOF {
			return clips, nil
		} else if err != nil {
			return nil, err
		}
		wav, err := os.ReadFile(filepath.Join(dir, c.File))
		if err != nil {
			return nil, err
		}
		c.pcm = wav[44:] // 16 kHz mono 16-bit, with the shortest header
		clips = append(clips, c)
	}
}

func nvidiaSMI(field string) []string {
	out, err := exec.Command("nvidia-smi", "--query-gpu="+field, "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil
	}
	return strings.Split(strings.TrimSpace(strings.ReplaceAll(string(out), "\r", "")), "\n")
}

func gpuNames() string {
	gpus := nvidiaSMI("name,driver_version")
	if gpus == nil {
		return "unknown GPU"
	}
	return strings.ReplaceAll(strings.Join(gpus, "; "), ",", ", driver")
}

// gpuMemory is the MiB in use on all GPUs, -1 when it is not known.
func gpuMemory() int {
	used := nvidiaSMI("memory.used")
	if used == nil {
		return -1
	}
	total := 0
	for _, s := range used {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			return -1
		}
		total += n
	}
	return total
}

func revision() string {
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, s := range info.Settings {
			if s.Key == "vcs.revision" {
				return s.Value[:min(10, len(s.Value))]
			}
		}
	}
	return "unknown"
}

func mean(x []float64) float64 {
	sum := 0.0
	for _, v := range x {
		sum += v
	}
	return sum / float64(max(1, len(x)))
}

// median of x, which is sorted.
func median(x []float64) float64 {
	return (x[(len(x)-1)/2] + x[len(x)/2]) / 2
}
