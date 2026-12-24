package main

import (
	"encoding/json"
	"errors"
	"io"
	"slices"
	"strings"
	"testing"
)

func checks(t *testing.T) []Check {
	t.Helper()
	loaded, err := load(tableBytes)
	if err != nil {
		t.Fatal(err)
	}
	return loaded
}

func TestDroppedRenamedOrDuplicatedCheckIsRefused(t *testing.T) {
	text := string(tableBytes)
	for _, id := range checkIDs {
		if _, err := load([]byte(strings.Replace(text, `"`+id+`"`, `"other"`, 1))); err == nil {
			t.Errorf("renamed %s was accepted", id)
		}
	}
	var table map[string]any
	if err := json.Unmarshal(tableBytes, &table); err != nil {
		t.Fatal(err)
	}
	all := table["checks"].([]any)
	for i := range all {
		for name, changed := range map[string][]any{
			"dropped":    slices.Delete(slices.Clone(all), i, i+1),
			"duplicated": append(slices.Clone(all), all[i]),
		} {
			table["checks"] = changed
			data, err := json.Marshal(table)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := load(data); err == nil {
				t.Errorf("%s check %d was accepted", name, i)
			}
		}
	}
}

func TestPlanCoversEveryCellWithoutLaunching(t *testing.T) {
	var got []string
	for _, cell := range plan(checks(t), strings.Repeat("0", 40)) {
		got = append(got, cell.Check+" "+cell.GPU)
		if (cell.Blocked == "") != (len(cell.Argv) != 0) {
			t.Errorf("%v: a cell is either blocked or has a command", cell)
		}
	}
	want := []string{
		"architecture-sweep T4", "architecture-sweep A10", "architecture-sweep A100-40GB",
		"architecture-sweep L40S", "architecture-sweep H200", "architecture-sweep B200",
		"architecture-sweep RTX-PRO-6000", "architecture-sweep B300",
		"older-driver H200", "sanitizer L4", "multi-gpu L40S:2",
	}
	if !slices.Equal(got, want) {
		t.Errorf("cells %v, want %v", got, want)
	}
}

const goodRecord = `GPU_PROBE {"check":"multi-gpu","ok":true,"probe_sha256":"p","table_sha256":"t"}`

func TestRecordMustMatch(t *testing.T) {
	if err := accept("log\n"+goodRecord+"\n", "multi-gpu", "p", "t"); err != nil {
		t.Fatal(err)
	}
	for name, output := range map[string]string{
		"absent":      "1 passed, 3 skipped",
		"twice":       goodRecord + "\n" + goodRecord,
		"other check": strings.Replace(goodRecord, "multi-gpu", "sanitizer", 1),
		"other probe": strings.Replace(goodRecord, `"p"`, `"q"`, 1),
		"other table": strings.Replace(goodRecord, `"t"`, `"u"`, 1),
		"not ok":      strings.Replace(goodRecord, "true", "false", 1),
	} {
		if accept(output, "multi-gpu", "p", "t") == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

func TestVerdicts(t *testing.T) {
	record := `GPU_PROBE {"check":"multi-gpu","ok":true,"probe_sha256":"p","table_sha256":"` + digest(tableBytes) + `"}`
	passing := func([]string) (string, error) { return record, nil }
	failing := func([]string) (string, error) { return record, errors.New("exit status 1") }
	silent := func([]string) (string, error) { return "", nil }
	cell := Cell{Check: "multi-gpu", GPU: "L40S:2", Argv: []string{"x"}, Probed: true}
	blocked := Cell{Check: "older-driver", GPU: "H200", Blocked: "why"}
	for name, test := range map[string]struct {
		cells   []Cell
		partial bool
		run     runner
		want    int
	}{
		"all passed":       {[]Cell{cell}, false, passing, 0},
		"launcher failed":  {[]Cell{cell}, false, failing, 1},
		"no record":        {[]Cell{cell}, false, silent, 1},
		"one blocked":      {[]Cell{cell, blocked}, false, passing, 2},
		"failed and block": {[]Cell{blocked, cell}, false, failing, 1},
		"selection":        {[]Cell{cell}, true, passing, 2},
		"nothing":          {nil, false, passing, 2},
	} {
		if got := dispatch(test.cells, test.partial, test.run, "p", io.Discard); got != test.want {
			t.Errorf("%s: exit %d, want %d", name, got, test.want)
		}
	}
	// The table as committed cannot pass while a check is blocked.
	audit := func(argv []string) (string, error) {
		if i := slices.Index(argv, "--probe"); i >= 0 {
			return strings.Replace(record, "multi-gpu", argv[i+1], 1), nil
		}
		return "", nil
	}
	if got := dispatch(plan(checks(t), "c"), false, audit, "p", io.Discard); got != 2 {
		t.Errorf("committed table: exit %d, want 2", got)
	}
}
