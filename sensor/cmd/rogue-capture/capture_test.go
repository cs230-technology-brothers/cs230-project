package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"rogue/sensor/internal/proto"
)

func TestParseFlags(t *testing.T) {
	ok := [][]string{
		{"--agent-uid", "rogue"},
		{"--dump-json", "--scope", "cgroup:/"},
		{"--dump-json", "--scope", "cgroup:/lab", "--bash", "/bin/bash", "--bash", "/usr/local/bin/bash"},
		{"--lab-host", "--agent-uid", "998"},
	}
	for _, a := range ok {
		if _, err := parseFlags(a, io.Discard); err != nil {
			t.Errorf("%q: %v", a, err)
		}
	}
	bad := [][]string{
		{},                                 // no agent uid
		{"--dump-json"},                    // no explicit scope
		{"--dump-json", "--scope", "self"}, // not cgroup:
		{"--dump-json", "--scope", "cgroup:/", "--lab-host"},
		{"--agent-uid", "1", "--stats-interval", "10ms"},
		{"--agent-uid", "1", "extra"},
	}
	for _, a := range bad {
		if _, err := parseFlags(a, io.Discard); err == nil {
			t.Errorf("%q: no error", a)
		}
	}
	c, _ := parseFlags([]string{"--agent-uid", "1"}, io.Discard)
	if len(c.bash) != 1 || c.bash[0] != "/usr/bin/bash" {
		t.Errorf("default bash %q", c.bash)
	}
}

func TestReadConfig(t *testing.T) {
	scope, lab, err := readConfig(strings.NewReader("# x\nserver = \"http://proxy:8080\"\nscope = \"cgroup:/\"  # root\nlab_host = true\n"))
	if err != nil || scope != "cgroup:/" || !lab {
		t.Fatalf("got %q %v %v", scope, lab, err)
	}
	for _, s := range []string{"scope = cgroup:/\n", "scope = \"a\\\"b\"\n", "scope = \"/\" x\n", "lab_host = yes\n", "junk\n"} {
		if _, _, err := readConfig(strings.NewReader(s)); err == nil {
			t.Errorf("%q: no error", s)
		}
	}
	dir := t.TempDir()
	path := dir + "/sensor.toml"
	if err := os.WriteFile(path, []byte("scope = \"cgroup:/lab\"\nlab_host = true\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	c, err := parseFlags([]string{"--config", path, "--agent-uid", "1"}, io.Discard)
	if err != nil || c.scope != "cgroup:/lab" || !c.labHost {
		t.Fatalf("config: %+v %v", c, err)
	}
	c, err = parseFlags([]string{"--config", path, "--agent-uid", "1", "--scope", "self", "--lab-host=false"}, io.Discard)
	if err != nil || c.scope != "self" || c.labHost {
		t.Fatalf("flags win: %+v %v", c, err)
	}
	if _, err := parseFlags([]string{"--config", dir + "/missing", "--agent-uid", "1"}, io.Discard); err == nil {
		t.Error("missing config: no error")
	}
}

func TestScopeDir(t *testing.T) {
	cases := []struct {
		spec    string
		labHost bool
		want    string
	}{
		{"", false, "/cg/system.slice/x.service"},
		{"self", false, "/cg/system.slice/x.service"},
		{"", true, "/cg"},
		{"cgroup:/", false, "/cg"},
		{"cgroup:/lab/a", false, "/cg/lab/a"},
		{"cgroup:/system.slice/docker-1.scope", false, "/cg/system.slice/docker-1.scope"},
		{"cgroup:/user.slice", true, "/cg/user.slice"},
	}
	for _, c := range cases {
		got, err := scopeDir(c.spec, c.labHost, "/cg", "/system.slice/x.service")
		if err != nil || got != c.want {
			t.Errorf("scopeDir(%q, %v) = %q, %v; want %q", c.spec, c.labHost, got, err, c.want)
		}
	}
	for _, spec := range []string{
		"cgroup:lab", "cgroup:/a/../..", "cgroup:/a/", "host", "cgroup:",
		"cgroup:/user.slice", "cgroup:/system.slice", "cgroup:/user.slice/user-1000.slice", "cgroup:/machine.slice",
	} {
		if _, err := scopeDir(spec, false, "/cg", "/"); err == nil {
			t.Errorf("scopeDir(%q): no error", spec)
		}
	}
}

func TestSelfCgroup(t *testing.T) {
	p, err := selfCgroup(strings.NewReader("1:name=systemd:/x\n0::/user.slice/a.scope\n"))
	if err != nil || p != "/user.slice/a.scope" {
		t.Errorf("selfCgroup = %q, %v", p, err)
	}
	if _, err := selfCgroup(strings.NewReader("1:cpu:/x\n")); err == nil {
		t.Error("cgroup v1 only: no error")
	}
}

func drain(q *queue) string {
	q.close()
	var got []string
	for {
		f, _, ok := q.pop()
		if !ok {
			break
		}
		got = append(got, string(f))
	}
	return strings.Join(got, ",")
}

func TestQueueDropsOldest(t *testing.T) {
	q := newQueue(10)
	for _, f := range []string{"aaaa", "bbbb", "cccc", "dddddddddddd"} {
		q.push(keep, []byte(f))
	}
	dropped, n := q.stats()
	if dropped != 2 || n != 8 {
		t.Fatalf("dropped %d bytes %d", dropped, n)
	}
	q.push(keep, []byte("ee"))
	if got := drain(q); got != "bbbb,cccc,ee" {
		t.Fatalf("got %q", got)
	}
}

func TestQueueEvictsExecFramesFirst(t *testing.T) {
	q := newQueue(12)
	q.push(bulk, []byte("e1e1"))
	q.push(keep, []byte("l1l1"))
	q.push(bulk, []byte("e2e2"))
	q.push(keep, []byte("l2l2")) // evicts e1
	q.push(keep, []byte("l3l3")) // evicts e2
	q.push(bulk, []byte("e3e3")) // an exec never evicts a line: dropped
	if dropped, _ := q.stats(); dropped != 3 {
		t.Fatalf("dropped %d", dropped)
	}
	q.push(keep, []byte("l4l4")) // no exec left: the oldest line goes
	if got := drain(q); got != "l2l2,l3l3,l4l4" {
		t.Fatalf("got %q", got)
	}
}

func TestQueueKeepsPushOrderAndRequeuesAtHead(t *testing.T) {
	q := newQueue(100)
	for i, f := range []string{"e1", "l1", "e2", "l2"} {
		q.push([]class{bulk, keep}[i%2], []byte(f))
	}
	f, cls, _ := q.pop()
	if string(f) != "e1" || cls != bulk {
		t.Fatalf("first %q %v", f, cls)
	}
	q.unpop(cls, f)
	f, cls, _ = q.pop()
	q.unpop(cls, f)
	if got := drain(q); got != "e1,l1,e2,l2" {
		t.Fatalf("got %q", got)
	}
}

func fixed(s string, n int) []byte {
	b := make([]byte, n)
	copy(b, s)
	return b
}

func TestDecodeExecRing(t *testing.T) {
	argv := []byte("bash\x00-c\x00echo hi\x00")
	h := captureExecHdr{Type: recExec, Flags: 1<<0 | 1<<4, Ts: 9, StartNs: 8, ParentStartNs: 7, CgroupId: 6, Ino: 5,
		Pid: 100, Tgid: 100, Ppid: 1, NsTgid: 10, NsSid: 11, Uid: 1000, Loginuid: 4294967295, MntNs: 4026531841,
		Dev: 108 | 3<<20, Argc: 3, ArgvLen: uint32(len(argv))}
	var raw bytes.Buffer
	if err := binary.Write(&raw, binary.LittleEndian, &h); err != nil {
		t.Fatal(err)
	}
	raw.Write(fixed("/usr/bin/bash", pathLen))
	raw.Write(fixed("/bin/bash", pathLen))
	raw.Write(fixed("", pathLen))
	raw.Write(fixed("bash", nameLen))
	raw.Write(argv)
	rec, err := decodeExecRing(raw.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	e := rec.(*proto.Exec)
	if e.Path != "/usr/bin/bash" || e.Filename != "/bin/bash" || e.Dentry != "bash" || e.Interp != "" ||
		!e.HasTTY || !e.FilenameTruncated || e.ArgvTruncated || e.DevMajor != 3 || e.DevMinor != 108 ||
		!bytes.Equal(e.Argv, argv) || e.LoginUID != 4294967295 || e.NsSid != 11 {
		t.Fatalf("got %+v", e)
	}
	if _, err := decodeExecRing(raw.Bytes()[:raw.Len()-1]); err == nil {
		t.Fatal("short argv: no error")
	}

	x := captureExitEvent{Type: recExit, Ts: 1, Pid: 5, Tgid: 5, ExitCode: 7<<8 | 0x80 | 6}
	raw.Reset()
	_ = binary.Write(&raw, binary.LittleEndian, &x)
	rec, err = decodeExecRing(raw.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if ex := rec.(*proto.Exit); ex.Code != 7 || ex.Signal != 6 || !ex.CoreDumped {
		t.Fatalf("got %+v", ex)
	}
}

func TestDecodeLineRing(t *testing.T) {
	text := "echo cont \\"
	h := captureLineHdr{Type: recLine, Flags: 3, Ts: 1, Pid: 7, Tgid: 7, Len: uint32(len(text))}
	var raw bytes.Buffer
	_ = binary.Write(&raw, binary.LittleEndian, &h)
	raw.WriteString(text)
	rec, err := decodeLineRing(raw.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if l := rec.(*proto.Line); string(l.Text) != text || !l.HasTTY || !l.Truncated {
		t.Fatalf("got %+v", l)
	}
	h = captureLineHdr{Type: recBoundary, Ret: -1, Pid: 7, Tgid: 7}
	raw.Reset()
	_ = binary.Write(&raw, binary.LittleEndian, &h)
	rec, err = decodeLineRing(raw.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if b := rec.(*proto.Boundary); b.Ret != -1 {
		t.Fatalf("got %+v", b)
	}
	h = captureLineHdr{Type: recLine, Len: 5}
	raw.Reset()
	_ = binary.Write(&raw, binary.LittleEndian, &h)
	raw.WriteString("abc")
	if _, err := decodeLineRing(raw.Bytes()); err == nil {
		t.Fatal("short line: no error")
	}
}

func TestBootID(t *testing.T) {
	const want = "0f5c2a3e-8d1b-4c6a-9e7f-112233445566"
	for _, s := range []string{want, "0f5c2a3e8d1b4c6a9e7f112233445566", "0F5C2A3E8D1B4C6A9E7F112233445566\n"} {
		if got, err := normalizeBootID(s); err != nil || got != want {
			t.Errorf("%q: got %q %v", s, got, err)
		}
	}
	for _, s := range []string{"", "0f5c2a3e", want + "0", "zf5c2a3e8d1b4c6a9e7f112233445566"} {
		if _, err := normalizeBootID(s); err == nil {
			t.Errorf("%q: no error", s)
		}
	}
	// systemd's %b (no dashes) gives the same id as the kernel's file
	c, err := parseFlags([]string{"--agent-uid", "1", "--boot-id", "0f5c2a3e8d1b4c6a9e7f112233445566"}, io.Discard)
	if err != nil || c.bootID != want {
		t.Fatalf("--boot-id: %q %v", c.bootID, err)
	}
	if _, err := parseFlags([]string{"--agent-uid", "1", "--boot-id", "%b"}, io.Discard); err == nil {
		t.Error("an unexpanded specifier: no error")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "boot_id")
	if err := os.WriteFile(path, []byte(want+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, err := bootID("", path); err != nil || got != want {
		t.Errorf("from file: %q %v", got, err)
	}
	if got, err := bootID(c.bootID, filepath.Join(dir, "missing")); err != nil || got != want {
		t.Errorf("flag wins: %q %v", got, err)
	}
	// /proc/sys hidden and no flag: an error, never an empty id
	if got, err := bootID("", filepath.Join(dir, "missing")); err == nil {
		t.Errorf("missing file: %q, no error", got)
	}
}
