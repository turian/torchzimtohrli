// Command gpu_release plans, and with -run rents GPUs for, the custom-CUDA
// release checks in checks.json. Build it, as go run loses the exit status, and
// run it from the repository root (see docs/release.md):
//
//	go build -C tools/gpu_release -o "$PWD/dist/gpu_release" .
//	dist/gpu_release -commit SHA
//
// Without -run it only prints the plan. It exits 0 when every cell of every
// check passed, 1 when a cell failed and 2 when a check is blocked, only part of
// the table was selected, or the input is unusable.
package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
)

//go:embed checks.json
var tableBytes []byte

// checkIDs is the release list. A check dropped from or renamed in the table is refused.
var checkIDs = []string{"architecture-sweep", "older-driver", "sanitizer", "multi-gpu"}

const probePath = "tools/gpu_release/probe.py"

type Process struct {
	Name     string   `json:"name"`
	Files    []string `json:"files"`
	Select   string   `json:"select"`
	Required []string `json:"required"`
}

type Check struct {
	ID           string    `json:"id"`
	Title        string    `json:"title"`
	Launcher     string    `json:"launcher"`
	GPUs         []string  `json:"gpus"`
	AdvisoryGPUs []string  `json:"advisory_gpus"`
	Processes    []Process `json:"processes"`
	Blocked      string    `json:"blocked"`
}

// Cell is one check on one GPU: one sandbox.
type Cell struct {
	Check   string
	GPU     string
	Argv    []string
	Probed  bool
	Blocked string
}

func load(data []byte) ([]Check, error) {
	var table struct {
		Schema string  `json:"schema"`
		Checks []Check `json:"checks"`
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&table); err != nil {
		return nil, err
	}
	if table.Schema != "torchzimtohrli-gpu-release-checks-v1" {
		return nil, fmt.Errorf("unknown schema %q", table.Schema)
	}
	var ids []string
	for _, check := range table.Checks {
		ids = append(ids, check.ID)
		if len(check.GPUs) == 0 {
			return nil, fmt.Errorf("%s names no GPU", check.ID)
		}
		if check.Blocked != "" {
			continue
		}
		switch check.Launcher {
		case "tools/modal_cuda.py":
			// Two isolated processes per probed cell.
			if len(check.Processes) != 2 {
				return nil, fmt.Errorf("%s needs two processes", check.ID)
			}
			for _, process := range check.Processes {
				if len(process.Files) == 0 || len(process.Required) == 0 {
					return nil, fmt.Errorf("%s/%s needs files and required tests", check.ID, process.Name)
				}
			}
		case "tools/cuda_audit.py":
			// The audit worker starts its own child processes.
			if len(check.Processes) != 0 {
				return nil, fmt.Errorf("%s: the audit takes no processes", check.ID)
			}
		default:
			return nil, fmt.Errorf("%s has no launcher and no blocked reason", check.ID)
		}
	}
	if !slices.Equal(ids, checkIDs) {
		return nil, fmt.Errorf("checks are %v, want %v", ids, checkIDs)
	}
	return table.Checks, nil
}

func plan(checks []Check, commit string) []Cell {
	var cells []Cell
	for _, check := range checks {
		for _, gpu := range slices.Concat(check.GPUs, check.AdvisoryGPUs) {
			cell := Cell{Check: check.ID, GPU: gpu, Blocked: check.Blocked}
			if check.Blocked == "" {
				cell.Argv = []string{"uv", "run", "--script", check.Launcher, "--commit", commit, "--gpu", gpu, "--run"}
				switch check.Launcher {
				case "tools/modal_cuda.py":
					cell.Probed = true
					cell.Argv = append(cell.Argv, "--probe", check.ID)
				case "tools/cuda_audit.py":
					// The Google comparison is not one of the four checks.
					cell.Argv = append(cell.Argv, "--skip-cpp")
				}
			}
			cells = append(cells, cell)
		}
	}
	return cells
}

// accept requires exactly one probe record, for this check, from the probe and table we expect.
func accept(output, check, probeSHA, tableSHA string) error {
	var records []string
	for _, line := range strings.Split(output, "\n") {
		if record, found := strings.CutPrefix(strings.TrimRight(line, "\r"), "GPU_PROBE "); found {
			records = append(records, record)
		}
	}
	if len(records) != 1 {
		return fmt.Errorf("%d probe records, want 1", len(records))
	}
	var record struct {
		Check    string `json:"check"`
		OK       bool   `json:"ok"`
		ProbeSHA string `json:"probe_sha256"`
		TableSHA string `json:"table_sha256"`
	}
	if err := json.Unmarshal([]byte(records[0]), &record); err != nil {
		return err
	}
	switch {
	case record.Check != check:
		return fmt.Errorf("record is for %q", record.Check)
	case record.ProbeSHA != probeSHA:
		return errors.New("record is from another probe")
	case record.TableSHA != tableSHA:
		return errors.New("the commit holds another check table")
	case !record.OK:
		return errors.New("the probe reported a failure")
	}
	return nil
}

type runner func(argv []string) (string, error)

// dispatch runs the cells one after another and returns the exit status.
func dispatch(cells []Cell, partial bool, run runner, probeSHA string, out io.Writer) int {
	failed, blocked := false, partial
	for _, cell := range cells {
		if cell.Blocked != "" {
			blocked = true
			fmt.Fprintf(out, "BLOCKED %s %s: %s\n", cell.Check, cell.GPU, cell.Blocked)
			continue
		}
		output, err := run(cell.Argv)
		if err == nil && cell.Probed {
			err = accept(output, cell.Check, probeSHA, digest(tableBytes))
		}
		if err != nil {
			failed = true
			fmt.Fprintf(out, "FAIL %s %s: %v\n", cell.Check, cell.GPU, err)
		} else {
			fmt.Fprintf(out, "PASS %s %s\n", cell.Check, cell.GPU)
		}
	}
	switch {
	case failed:
		fmt.Fprintln(out, "VERDICT FAIL")
		return 1
	case blocked || len(cells) == 0:
		fmt.Fprintln(out, "VERDICT BLOCKED")
		return 2
	}
	fmt.Fprintln(out, "VERDICT PASS")
	return 0
}

func digest(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }

func main() {
	commit := flag.String("commit", "", "full 40-character public commit")
	repo := flag.String("repo", ".", "repository root")
	only := flag.String("check", "", "run one check; the verdict is then never PASS")
	execute := flag.Bool("run", false, "rent the GPUs; without it we only print the plan")
	flag.Parse()
	stop := func(err error) {
		fmt.Fprintln(os.Stderr, "BLOCKED", err)
		os.Exit(2)
	}
	if !regexp.MustCompile(`^[0-9a-f]{40}$`).MatchString(*commit) || flag.NArg() != 0 {
		stop(errors.New("supply -commit with a full 40-character lowercase commit and no other arguments"))
	}
	checks, err := load(tableBytes)
	if err != nil {
		stop(err)
	}
	cells := plan(checks, *commit)
	if *only != "" {
		cells = slices.DeleteFunc(cells, func(c Cell) bool { return c.Check != *only })
		if len(cells) == 0 {
			stop(fmt.Errorf("no check named %q", *only))
		}
	}
	if !*execute {
		for _, cell := range cells {
			if cell.Blocked != "" {
				fmt.Printf("BLOCKED %s %s: %s\n", cell.Check, cell.GPU, cell.Blocked)
			} else {
				fmt.Printf("PLAN %s %s: %s\n", cell.Check, cell.GPU, strings.Join(cell.Argv, " "))
			}
		}
		return
	}
	probe, err := exec.Command("git", "-C", *repo, "show", *commit+":"+probePath).Output()
	if err != nil {
		stop(fmt.Errorf("cannot read %s at %s: %w", probePath, *commit, err))
	}
	run := func(argv []string) (string, error) {
		var output bytes.Buffer
		command := exec.Command(argv[0], argv[1:]...)
		command.Dir = *repo
		both := io.MultiWriter(os.Stdout, &output)
		command.Stdout, command.Stderr = both, both
		err := command.Run()
		return output.String(), err
	}
	os.Exit(dispatch(cells, *only != "", run, digest(probe), os.Stdout))
}
