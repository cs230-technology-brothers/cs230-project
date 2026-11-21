package main

//go:generate go tool bpf2go -cc clang -target $GOARCH -type exec_hdr -type exit_event -type line_hdr capture ../../bpf/capture.bpf.c -- -I../../bpf -O2 -g -Wall

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/cilium/ebpf"
	"github.com/cilium/ebpf/link"
	"golang.org/x/sys/unix"

	"rogue/sensor/internal/proto"
)

// Kernel record types (capture.bpf.c enum rec_type).
const (
	recExec     = 1
	recExit     = 2
	recLine     = 3
	recBoundary = 4
)

const (
	pathLen = 512
	nameLen = 256
	noUID   = 0xffffffff
	// BPF stats indices 0..16 are proto counter ids 1..17.
	bpfStats = 17
)

var (
	execHdrSize = binary.Size(captureExecHdr{})
	exitSize    = binary.Size(captureExitEvent{})
	lineHdrSize = binary.Size(captureLineHdr{})
)

// The hello's bash list grows as replaced binaries are hooked again; these keep it well inside proto.MaxBody.
const (
	maxBashEntries = 32
	maxBashBytes   = 32 << 10
)

type probes struct {
	coll  *ebpf.Collection
	mu    sync.Mutex // guards links and bash after load: rehook runs on the stats tick, hello on a connection
	links []link.Link
	bash  []proto.Bash
	tried map[[2]uint64]bool // every (dev, ino) attachBash has seen, hooked or not
}

func (p *probes) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	for i := len(p.links) - 1; i >= 0; i-- {
		p.links[i].Close()
	}
	p.coll.Close()
}

// load loads the programs with the scope cgroup and self-exclusion (this process, and every task of excludeUID in
// this process's pid and user namespace unless it is noUID) configured, and attaches them.
func load(scope *os.File, pidnsInum, usernsInum uint32, excludeUID uint32, bash []string) (*probes, error) {
	spec, err := loadCapture()
	if err != nil {
		return nil, fmt.Errorf("load spec: %w", err)
	}
	if err := spec.Variables["cap_pidns_inum"].Set(pidnsInum); err != nil {
		return nil, err
	}
	if err := spec.Variables["cap_userns_inum"].Set(usernsInum); err != nil {
		return nil, err
	}
	if err := spec.Variables["excluded_uid"].Set(excludeUID); err != nil {
		return nil, err
	}
	coll, err := ebpf.NewCollection(spec)
	if err != nil {
		var ve *ebpf.VerifierError
		if errors.As(err, &ve) {
			return nil, fmt.Errorf("load: %+v", ve)
		}
		return nil, fmt.Errorf("load: %w", err)
	}
	p := &probes{coll: coll}
	if err := coll.Maps["scope"].Put(uint32(0), uint32(scope.Fd())); err != nil {
		p.Close()
		return nil, fmt.Errorf("scope map: %w", err)
	}
	if err := p.exclude(uint32(os.Getpid()), true); err != nil {
		p.Close()
		return nil, err
	}
	// The path hook goes first so exec never sees an exec-open it missed.
	for _, name := range []string{"on_file_open", "on_exec", "on_exit"} {
		l, err := link.AttachTracing(link.TracingOptions{Program: coll.Programs[name]})
		if err != nil {
			p.Close()
			return nil, fmt.Errorf("attach %s: %w", name, err)
		}
		p.links = append(p.links, l)
	}
	p.tried = map[[2]uint64]bool{}
	for _, b := range bash {
		p.bash = append(p.bash, p.attachBash(b, p.tried))
	}
	return p, nil
}

// bashList is a copy of the bash entries, for a hello.
func (p *probes) bashList() []proto.Bash {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]proto.Bash(nil), p.bash...)
}

// hooked counts the hooked bash entries (the bash_hooked gauge).
func (p *probes) hooked() uint64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := uint64(0)
	for _, b := range p.bash {
		if b.Status == proto.BashHooked {
			n++
		}
	}
	return n
}

// rehook hooks a configured bash path whose file is now another inode (a package upgrade replaced the binary, so new
// shells run a file the probes are not on). The old hooks stay for the shells still running the old file. Each new
// inode is tried once; the entries are appended to the hello's bash list, which is bounded. It returns the new
// entries.
func (p *probes) rehook(paths []string) []proto.Bash {
	p.mu.Lock()
	defer p.mu.Unlock()
	var added []proto.Bash
	size := 0
	for _, b := range p.bash {
		size += bashEntryBytes(b)
	}
	for _, path := range paths {
		if len(p.bash) >= maxBashEntries || size+2*len(path)+2*pathLen > maxBashBytes {
			break
		}
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil {
			continue
		}
		var st unix.Stat_t
		if unix.Stat(resolved, &st) != nil || p.tried[[2]uint64{st.Dev, st.Ino}] {
			continue
		}
		r := p.attachBash(path, p.tried)
		p.bash = append(p.bash, r)
		added = append(added, r)
		size += bashEntryBytes(r)
	}
	return added
}

// bashEntryBytes is the encoded size of one hello bash entry (capture-proto.md).
func bashEntryBytes(b proto.Bash) int {
	return 1 + 1 + 4 + 4 + 8 + 3*4 + len(b.Path) + len(b.Resolved) + len(b.Error)
}

// attachBash hooks readline and read_command of one bash binary, both or neither.
func (p *probes) attachBash(path string, seen map[[2]uint64]bool) proto.Bash {
	r := proto.Bash{Path: path, Status: proto.BashError}
	fail := func(err error) proto.Bash {
		r.Error = err.Error()
		if len(r.Error) > 256 {
			r.Error = r.Error[:256]
		}
		return r
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return fail(err)
	}
	if resolved, err = filepath.Abs(resolved); err != nil {
		return fail(err)
	}
	r.Resolved = resolved
	var st unix.Stat_t
	if err := unix.Stat(resolved, &st); err != nil {
		return fail(err)
	}
	r.DevMajor, r.DevMinor, r.Ino = unix.Major(st.Dev), unix.Minor(st.Dev), st.Ino
	key := [2]uint64{st.Dev, st.Ino}
	if seen[key] {
		r.Status = proto.BashDuplicate
		return r
	}
	seen[key] = true
	ex, err := link.OpenExecutable(resolved)
	if err != nil {
		return fail(err)
	}
	var got []link.Link
	for _, s := range []struct {
		sym, prog string
		bit       uint8
	}{{"readline", "on_readline", proto.SymReadline}, {"read_command", "on_read_command", proto.SymReadCommand}} {
		l, err := ex.UretprobeMulti([]string{s.sym}, p.coll.Programs[s.prog], nil)
		if err != nil {
			for _, g := range got {
				g.Close()
			}
			if errors.Is(err, link.ErrNoSymbol) {
				r.Status = proto.BashMissingSymbols
			}
			return fail(fmt.Errorf("%s: %w", s.sym, err))
		}
		got = append(got, l)
		r.Symbols |= s.bit
	}
	p.links = append(p.links, got...)
	r.Status = proto.BashHooked
	return r
}

func (p *probes) exclude(tgid uint32, on bool) error {
	m := p.coll.Maps["excluded"]
	if on {
		return m.Put(tgid, uint8(1))
	}
	err := m.Delete(tgid)
	if errors.Is(err, ebpf.ErrKeyNotExist) {
		return nil
	}
	return err
}

// counters sums the per-CPU BPF counters, as proto counters 1..17.
func (p *probes) counters() ([]proto.Counter, error) {
	out := make([]proto.Counter, 0, bpfStats)
	var perCPU []uint64
	for i := range bpfStats {
		if err := p.coll.Maps["stats"].Lookup(uint32(i), &perCPU); err != nil {
			return nil, err
		}
		var sum uint64
		for _, v := range perCPU {
			sum += v
		}
		out = append(out, proto.Counter{ID: uint16(i + 1), Value: sum})
	}
	return out, nil
}

func cstr(b []byte) string {
	if i := bytes.IndexByte(b, 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}

// decodeExecRing turns an exec-ring sample (exec or exit) into a proto record.
func decodeExecRing(raw []byte) (proto.Record, error) {
	if len(raw) < 4 {
		return nil, errors.New("short sample")
	}
	switch binary.LittleEndian.Uint32(raw) {
	case recExec:
		var h captureExecHdr
		if len(raw) < execHdrSize {
			return nil, errors.New("short exec")
		}
		if _, err := binary.Decode(raw[:execHdrSize], binary.LittleEndian, &h); err != nil {
			return nil, err
		}
		off := execHdrSize
		str := func(n int) string {
			s := cstr(raw[off : off+n])
			off += n
			return s
		}
		if len(raw) != execHdrSize+3*pathLen+nameLen+int(h.ArgvLen) || h.ArgvLen > proto.MaxArgv {
			return nil, fmt.Errorf("exec sample of %d bytes with argv_len %d", len(raw), h.ArgvLen)
		}
		e := &proto.Exec{
			TS: h.Ts, StartNs: h.StartNs, ParentStartNs: h.ParentStartNs, CgroupID: h.CgroupId, Ino: h.Ino,
			Pid: h.Pid, Tgid: h.Tgid, Ppid: h.Ppid, NsTgid: h.NsTgid, NsSid: h.NsSid, UID: h.Uid,
			LoginUID: h.Loginuid, MntNs: h.MntNs, DevMajor: h.Dev >> 20, DevMinor: h.Dev & 0xfffff, Argc: h.Argc,
			HasTTY: h.Flags&(1<<0) != 0, ArgvTruncated: h.Flags&(1<<1) != 0, PathMissing: h.Flags&(1<<2) != 0,
			PathTruncated: h.Flags&(1<<3) != 0, FilenameTruncated: h.Flags&(1<<4) != 0,
			InterpTruncated: h.Flags&(1<<5) != 0, DentryTruncated: h.Flags&(1<<6) != 0,
		}
		e.Path, e.Filename, e.Interp, e.Dentry = str(pathLen), str(pathLen), str(pathLen), str(nameLen)
		e.Argv = bytes.Clone(raw[off:])
		return e, nil
	case recExit:
		var x captureExitEvent
		if len(raw) < exitSize {
			return nil, errors.New("short exit")
		}
		if _, err := binary.Decode(raw[:exitSize], binary.LittleEndian, &x); err != nil {
			return nil, err
		}
		return &proto.Exit{
			TS: x.Ts, StartNs: x.StartNs, CgroupID: x.CgroupId, Pid: x.Pid, Tgid: x.Tgid,
			Code: (x.ExitCode >> 8) & 0xff, Signal: x.ExitCode & 0x7f, CoreDumped: x.ExitCode&0x80 != 0,
		}, nil
	}
	return nil, fmt.Errorf("unexpected type %d on the exec ring", binary.LittleEndian.Uint32(raw))
}

// decodeLineRing turns a line-ring sample (line or boundary) into a proto record.
func decodeLineRing(raw []byte) (proto.Record, error) {
	var h captureLineHdr
	if len(raw) < lineHdrSize {
		return nil, errors.New("short line sample")
	}
	if _, err := binary.Decode(raw[:lineHdrSize], binary.LittleEndian, &h); err != nil {
		return nil, err
	}
	switch h.Type {
	case recLine:
		if len(raw) != lineHdrSize+int(h.Len) || h.Len > proto.MaxLine {
			return nil, fmt.Errorf("line sample of %d bytes with len %d", len(raw), h.Len)
		}
		return &proto.Line{
			TS: h.Ts, StartNs: h.StartNs, CgroupID: h.CgroupId, Pid: h.Pid, Tgid: h.Tgid,
			HasTTY: h.Flags&1 != 0, Truncated: h.Flags&2 != 0, Text: bytes.Clone(raw[lineHdrSize:]),
		}, nil
	case recBoundary:
		return &proto.Boundary{TS: h.Ts, StartNs: h.StartNs, CgroupID: h.CgroupId, Pid: h.Pid, Tgid: h.Tgid, Ret: h.Ret}, nil
	}
	return nil, fmt.Errorf("unexpected type %d on the line ring", h.Type)
}
