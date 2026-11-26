package proto

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite the golden fixtures in sensor/testdata/proto/")

const fixtureDir = "../../testdata/proto"

func longArgv() []byte {
	b := []byte("bash\x00-c\x00echo ")
	return append(b, bytes.Repeat([]byte("a"), MaxArgv-len(b))...)
}

// The fixtures: stable values, one per record type, plus a truncated exec.
var fixtures = []struct {
	name string
	rec  Record
}{
	{"hello", &Hello{
		Proto: Version, Clock: Clock{BootNs: 1_000_000_000, RealtimeNs: 1_793_000_000_000_000_000},
		ScopeCgroupID: 4242, CaptureVersion: "0.1.0-test", Kernel: "6.17.0-1008-nvidia", Machine: "aarch64",
		BootID: "0b7c6b5e-6a39-4d0e-9a51-3f3c6a1d2e4f", Scope: "/sys/fs/cgroup",
		Bash: []Bash{
			{Path: "/bin/bash", Resolved: "/usr/bin/bash", Status: BashHooked, Symbols: SymReadline | SymReadCommand,
				DevMajor: 0, DevMinor: 108, Ino: 29753674},
			{Path: "/usr/local/bin/notbash", Resolved: "/usr/local/bin/notbash", Status: BashMissingSymbols,
				DevMajor: 0, DevMinor: 108, Ino: 777, Error: "symbol readline: not found"},
		},
	}},
	{"ack", &Ack{Proto: Version}},
	{"exec", &Exec{
		TS: 5_000_000_123, StartNs: 4_999_000_000, ParentStartNs: 2_000_000_000, CgroupID: 4242, Ino: 29753696,
		Pid: 31337, Tgid: 31337, Ppid: 31300, NsTgid: 812, NsSid: 700, UID: 1000, LoginUID: 4294967295,
		MntNs: 4026532901, DevMajor: 0, DevMinor: 108, Argc: 3,
		Path: "/usr/bin/dash", Filename: "/usr/bin/sh", Dentry: "dash", Argv: []byte("sh\x00-c\x00echo hi | wc -c\x00"),
	}},
	{"exec_truncated", &Exec{
		TS: 6_000_000_000, StartNs: 5_999_000_000, ParentStartNs: 2_000_000_000, CgroupID: 4242, Ino: 29753674,
		Pid: 31400, Tgid: 31400, Ppid: 31337, NsTgid: 900, NsSid: 700, UID: 0, LoginUID: 0, MntNs: 4026532901,
		DevMajor: 0, DevMinor: 108, Argc: 3, HasTTY: true, ArgvTruncated: true, PathMissing: true,
		PathTruncated: true, Filename: "/usr/bin/bash", Interp: "/usr/bin/bash", Dentry: "bash", Argv: longArgv(),
	}},
	{"exit", &Exit{TS: 7_000_000_000, StartNs: 4_999_000_000, CgroupID: 4242, Pid: 31337, Tgid: 31337, Code: 0,
		Signal: 15, CoreDumped: false}},
	{"line", &Line{TS: 8_000_000_000, StartNs: 1_500_000_000, CgroupID: 4242, Pid: 700, Tgid: 700, HasTTY: true,
		Text: []byte("echo cont \\")}},
	{"boundary", &Boundary{TS: 8_500_000_000, StartNs: 1_500_000_000, CgroupID: 4242, Pid: 700, Tgid: 700, Ret: 0}},
	{"stats", &Stats{TS: 9_000_000_000, NCPU: 20, Counters: []Counter{
		{CExecSeen, 203}, {CExecInScope, 28}, {CExecRingDrops, 0}, {CLineRingDrops, 0}, {CQueueDrops, 0},
		{CArgvTruncated, 1},
	}}},
	{"heartbeat", &Heartbeat{Clock: Clock{BootNs: 10_000_000_000, RealtimeNs: 1_793_000_009_000_000_000}}},
}

// The mixed stream: what an agent reads in order (the ack goes the other way and is not in it).
var mixed = []string{"hello", "exec", "line", "line", "boundary", "exec_truncated", "exit", "heartbeat", "stats"}

func golden(t *testing.T, name string, got []byte) {
	t.Helper()
	path := filepath.Join(fixtureDir, name)
	if *update {
		if err := os.WriteFile(path, got, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (run go test ./internal/proto -update to create it)", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("%s differs from the golden file (%d vs %d bytes)", name, len(got), len(want))
	}
}

func jsonLine(t *testing.T, r Record) []byte {
	t.Helper()
	b, err := MarshalJSON(r)
	if err != nil {
		t.Fatal(err)
	}
	return append(b, '\n')
}

func TestGolden(t *testing.T) {
	byName := map[string]Record{}
	for _, f := range fixtures {
		byName[f.name] = f.rec
		t.Run(f.name, func(t *testing.T) {
			frame, err := Encode(f.rec)
			if err != nil {
				t.Fatal(err)
			}
			golden(t, f.name+".bin", frame)
			golden(t, f.name+".json", jsonLine(t, f.rec))

			got, err := Read(bytes.NewReader(frame))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, f.rec) {
				t.Fatalf("round trip:\n got %+v\nwant %+v", got, f.rec)
			}
		})
	}

	var stream, lines []byte
	for _, n := range mixed {
		frame, err := Encode(byName[n])
		if err != nil {
			t.Fatal(err)
		}
		stream = append(stream, frame...)
		lines = append(lines, jsonLine(t, byName[n])...)
	}
	golden(t, "mixed.bin", stream)
	golden(t, "mixed.jsonl", lines)

	r := bytes.NewReader(stream)
	for i, n := range mixed {
		got, err := Read(r)
		if err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
		if !reflect.DeepEqual(got, byName[n]) {
			t.Fatalf("record %d (%s) differs", i, n)
		}
	}
	if _, err := Read(r); !errors.Is(err, io.EOF) {
		t.Fatalf("want EOF at end of stream, got %v", err)
	}
}

func TestJSONHasType(t *testing.T) {
	for _, f := range fixtures {
		var m map[string]any
		if err := json.Unmarshal(jsonLine(t, f.rec), &m); err != nil {
			t.Fatal(err)
		}
		if m["type"] != f.rec.Type().String() {
			t.Fatalf("%s: type %v", f.name, m["type"])
		}
	}
}

func TestSplitArgv(t *testing.T) {
	cases := map[string][]string{
		"":                  {},
		"ls\x00":            {"ls"},
		"sh\x00-c\x00x\x00": {"sh", "-c", "x"},
		"a\x00\x00b\x00":    {"a", "", "b"},
		"bash\x00-c\x00ec":  {"bash", "-c", "ec"},
	}
	for in, want := range cases {
		if got := SplitArgv([]byte(in)); !reflect.DeepEqual(got, want) {
			t.Errorf("SplitArgv(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestDecodeErrors(t *testing.T) {
	exec, _ := Encode(fixtures[2].rec)
	hello, _ := Encode(fixtures[0].rec)
	oversize := append([]byte(nil), exec...)
	le.PutUint32(oversize, MaxBody+1)
	reserved := append([]byte(nil), exec...)
	reserved[6] = 1
	badMagic := append([]byte(nil), hello...)
	badMagic[HeaderSize] = 'X'
	trailing := append([]byte(nil), exec...)
	trailing = append(trailing, 0)
	le.PutUint32(trailing, le.Uint32(trailing)+1)
	bigArgv := append([]byte(nil), exec...)
	// The argv length is the last u32 before the argv bytes.
	argvLen := len(bigArgv) - len("sh\x00-c\x00echo hi | wc -c\x00") - 4
	le.PutUint32(bigArgv[argvLen:], MaxArgv+1)

	cases := map[string][]byte{
		"short header": exec[:5],
		"short body":   exec[:len(exec)-1],
		"oversize":     oversize,
		"reserved":     reserved,
		"bad magic":    badMagic,
		"trailing":     trailing,
		"big argv":     bigArgv,
	}
	for name, b := range cases {
		if _, err := Read(bytes.NewReader(b)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestUnknownTypeSkipped(t *testing.T) {
	frame, _ := Encode(&Unknown{T: 99, Body: []byte("future")})
	hb, _ := Encode(fixtures[len(fixtures)-1].rec)
	r := bytes.NewReader(append(frame, hb...))
	first, err := Read(r)
	if err != nil {
		t.Fatal(err)
	}
	if u, ok := first.(*Unknown); !ok || u.T != 99 {
		t.Fatalf("got %#v", first)
	}
	if second, err := Read(r); err != nil || second.Type() != TypeHeartbeat {
		t.Fatalf("got %v, %v", second, err)
	}
}

func TestEncodeRejectsOversize(t *testing.T) {
	_, err := Encode(&Unknown{T: 99, Body: make([]byte, MaxBody+1)})
	if err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("got %v", err)
	}
}
