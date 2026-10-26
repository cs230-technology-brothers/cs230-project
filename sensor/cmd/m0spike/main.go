// Command m0spike is the M0 feasibility spike for rogue-capture: it loads exec, exit and bash readline probes scoped
// in-kernel to one cgroup v2 subtree (by default the caller's own cgroup namespace root, i.e. the lab container) and
// prints every event as a JSON line. Lab containers only; it refuses the host's root cgroup.
package main

//go:generate go tool bpf2go -cc clang -target $GOARCH -type exec_event -type exit_event -type line_event -type boundary_event m0 ../../bpf/m0.bpf.c -- -I../../bpf -O2 -g -Wall

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/cilium/ebpf"
	"github.com/cilium/ebpf/link"
	"github.com/cilium/ebpf/ringbuf"
	"github.com/cilium/ebpf/rlimit"
	"golang.org/x/sys/unix"
)

var statNames = []string{
	"exec_seen", "exec_in_scope", "exit_seen", "exit_in_scope", "line_seen", "line_in_scope",
	"boundary_seen", "boundary_in_scope", "open_exec_seen", "open_exec_in_scope", "ringbuf_drops", "path_miss",
	"argv_truncated",
}

func cstr[T int8 | uint8](b []T) string {
	out := make([]byte, 0, len(b))
	for _, c := range b {
		if c == 0 {
			break
		}
		out = append(out, byte(c))
	}
	return string(out)
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "m0spike: "+format+"\n", args...)
	os.Exit(1)
}

func main() {
	scopeDir := flag.String("scope", "/sys/fs/cgroup", "cgroup v2 directory whose subtree is captured")
	bash := flag.String("bash", "/usr/bin/bash", "bash binary for the readline and read_command uretprobes")
	progs := flag.String("progs", "exec,exit,path,readline,read_command", "programs to load and attach")
	uprobeMode := flag.String("uprobe", "multi", "uretprobe attach: multi (uprobe_multi link) or perf (perf_event_open)")
	duration := flag.Duration("duration", 0, "stop after this long (0: until SIGINT or SIGTERM)")
	quiet := flag.Bool("quiet", false, "print only the final stats")
	flag.Parse()

	want := map[string]bool{}
	for _, p := range strings.Split(*progs, ",") {
		want[p] = true
	}

	var sfs unix.Statfs_t
	if err := unix.Statfs(*scopeDir, &sfs); err != nil || sfs.Type != unix.CGROUP2_SUPER_MAGIC {
		fatal("%s is not a cgroup v2 directory", *scopeDir)
	}
	var st unix.Stat_t
	if err := unix.Stat(*scopeDir, &st); err != nil {
		fatal("stat %s: %v", *scopeDir, err)
	}
	if st.Ino == 1 {
		fatal("%s is the host's root cgroup; host-wide capture is not allowed in the spike (run it in a lab container)", *scopeDir)
	}

	if err := rlimit.RemoveMemlock(); err != nil {
		fmt.Fprintf(os.Stderr, "m0spike: memlock: %v\n", err)
	}

	spec, err := loadM0()
	if err != nil {
		fatal("load spec: %v", err)
	}
	if err := spec.Variables["self_tgid"].Set(uint32(os.Getpid())); err != nil {
		fatal("set self_tgid: %v", err)
	}
	progNames := map[string][]string{
		"exec":         {"on_exec"},
		"exit":         {"on_exit"},
		"path":         {"on_file_open"},
		"readline":     {"on_readline", "on_readline_multi"},
		"read_command": {"on_read_command", "on_read_command_multi"},
	}
	keep := map[string]bool{}
	for k, names := range progNames {
		if want[k] {
			for _, n := range names {
				keep[n] = true
			}
		}
	}
	for name := range spec.Programs {
		if !keep[name] {
			delete(spec.Programs, name)
		}
	}
	coll, err := ebpf.NewCollection(spec)
	if err != nil {
		var ve *ebpf.VerifierError
		if errors.As(err, &ve) {
			fatal("load: %+v", ve)
		}
		fatal("load: %v", err)
	}
	defer coll.Close()

	scope, err := os.Open(*scopeDir)
	if err != nil {
		fatal("open scope: %v", err)
	}
	defer scope.Close()
	if err := coll.Maps["scope"].Put(uint32(0), uint32(scope.Fd())); err != nil {
		fatal("scope map: %v", err)
	}

	var links []link.Link
	defer func() {
		for _, l := range links {
			l.Close()
		}
	}()
	attached := map[string]string{}
	for _, name := range []string{"on_file_open", "on_exec", "on_exit"} {
		if p := coll.Programs[name]; p != nil {
			l, err := link.AttachTracing(link.TracingOptions{Program: p})
			if err != nil {
				fatal("attach %s: %v", name, err)
			}
			links = append(links, l)
			attached[name] = "ok"
		}
	}
	if want["readline"] || want["read_command"] {
		ex, err := link.OpenExecutable(*bash)
		if err != nil {
			fatal("open %s: %v", *bash, err)
		}
		attach := func(sym, prog string) {
			var l link.Link
			var err error
			if *uprobeMode == "multi" {
				l, err = ex.UretprobeMulti([]string{sym}, coll.Programs[prog+"_multi"], nil)
			} else {
				l, err = ex.Uretprobe(sym, coll.Programs[prog], nil)
			}
			if err != nil {
				attached[sym] = err.Error()
				return
			}
			links = append(links, l)
			attached[sym] = "ok (" + *uprobeMode + ")"
		}
		if want["readline"] {
			attach("readline", "on_readline")
		}
		if want["read_command"] {
			attach("read_command", "on_read_command")
		}
	}

	rd, err := ringbuf.NewReader(coll.Maps["events"])
	if err != nil {
		fatal("ringbuf: %v", err)
	}
	defer rd.Close()

	out := bufio.NewWriter(os.Stdout)
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)
	ready, _ := json.Marshal(map[string]any{"type": "ready", "scope": *scopeDir, "scope_cgroup_id": st.Ino, "attached": attached})
	fmt.Fprintln(os.Stderr, string(ready))

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if *duration > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, *duration)
		defer cancel()
	}
	go func() {
		<-ctx.Done()
		rd.Close()
	}()

	received := map[string]int{}
	for {
		rec, err := rd.Read()
		if err != nil {
			if errors.Is(err, ringbuf.ErrClosed) {
				break
			}
			fmt.Fprintf(os.Stderr, "m0spike: read: %v\n", err)
			continue
		}
		ev := decode(rec.RawSample)
		received[ev["type"].(string)]++
		if !*quiet {
			_ = enc.Encode(ev)
			_ = out.Flush()
		}
	}

	final := map[string]any{"type": "stats", "received": received}
	var perCPU []uint64
	for i, name := range statNames {
		if err := coll.Maps["stats"].Lookup(uint32(i), &perCPU); err != nil {
			fatal("stats: %v", err)
		}
		var sum uint64
		for _, v := range perCPU {
			sum += v
		}
		final[name] = sum
	}
	_ = enc.Encode(final)
	_ = out.Flush()
}

func decode(raw []byte) map[string]any {
	r := bytes.NewReader(raw)
	switch binary.LittleEndian.Uint32(raw) {
	case 1:
		var e m0ExecEvent
		_ = binary.Read(r, binary.LittleEndian, &e)
		argv := []string{}
		if e.ArgvLen > 0 {
			args := e.Argv[:e.ArgvLen]
			b := make([]byte, len(args))
			for i, c := range args {
				b[i] = byte(c)
			}
			argv = strings.Split(strings.TrimSuffix(string(b), "\x00"), "\x00")
		}
		return map[string]any{
			"type": "exec", "pid": e.Pid, "tgid": e.Tgid, "ppid": e.Ppid, "ns_tgid": e.NsTgid, "sid": e.Sid,
			"uid": e.Uid, "loginuid": e.Loginuid, "has_tty": e.HasTty == 1, "mnt_ns": e.MntNs,
			"dev": fmt.Sprintf("%d:%d", e.Dev>>20, e.Dev&0xfffff), // kernel-internal MKDEV encoding
			"ino": e.Ino, "cgroup_id": e.CgroupId, "ts": e.Ts, "comm": cstr(e.Comm[:]),
			"dentry": cstr(e.Dentry[:]), "filename": cstr(e.Filename[:]), "interp": cstr(e.Interp[:]),
			"path": cstr(e.Path[:]), "path_found": e.PathFound == 1, "argc": e.Argc, "argv": argv,
			"argv_truncated": e.ArgvTrunc == 1,
		}
	case 2:
		var e m0ExitEvent
		_ = binary.Read(r, binary.LittleEndian, &e)
		return map[string]any{
			"type": "exit", "pid": e.Pid, "tgid": e.Tgid, "exit_status": e.ExitCode >> 8, "exit_signal": e.ExitCode & 0x7f,
			"cgroup_id": e.CgroupId, "ts": e.Ts,
		}
	case 3:
		var e m0LineEvent
		_ = binary.Read(r, binary.LittleEndian, &e)
		return map[string]any{
			"type": "readline", "pid": e.Pid, "tgid": e.Tgid, "has_tty": e.HasTty == 1, "comm": cstr(e.Comm[:]),
			"cgroup_id": e.CgroupId, "ts": e.Ts, "line": cstr(e.Line[:]), "truncated": e.Trunc == 1,
		}
	case 4:
		var e m0BoundaryEvent
		_ = binary.Read(r, binary.LittleEndian, &e)
		return map[string]any{"type": "read_command", "pid": e.Pid, "tgid": e.Tgid, "ret": e.Ret, "cgroup_id": e.CgroupId, "ts": e.Ts}
	}
	return map[string]any{"type": "unknown", "len": len(raw)}
}
