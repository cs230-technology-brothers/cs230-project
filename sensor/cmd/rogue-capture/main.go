// Command rogue-capture is the privileged half of the ROGUE endpoint sensor. It loads the eBPF programs (exec, exit,
// exec path, bash readline and read_command), scoped in-kernel to one cgroup v2 subtree, and streams capture_proto v1
// records (docs/design/capture-proto.md) to one local agent over a Unix socket. It opens no network socket, writes no
// files besides the socket, and logs only counters and errors, never argv or line text.
package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/cilium/ebpf"
	"github.com/cilium/ebpf/ringbuf"
	"github.com/cilium/ebpf/rlimit"
	"golang.org/x/sys/unix"

	"rogue/sensor/internal/proto"
)

var version = "dev"

const (
	queueBytes        = 16 << 20
	heartbeatInterval = 5 * time.Second
	drainTimeout      = 3 * time.Second
)

type userStats struct {
	execRecords, lineRecords, decodeErrors              atomic.Uint64
	peerRejected, busyRejected, sendErrors, connections atomic.Uint64
	handshakeErrors                                     atomic.Uint64
}

func main() {
	slog.SetDefault(slog.New(slog.NewJSONHandler(os.Stderr, nil)))
	cfg, err := parseFlags(os.Args[1:], os.Stderr)
	if errors.Is(err, flag.ErrHelp) {
		os.Exit(0)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "rogue-capture:", err)
		os.Exit(2)
	}
	if err := run(cfg); err != nil {
		slog.Error("fatal", "err", err)
		os.Exit(1)
	}
}

func clock() proto.Clock {
	var b, r unix.Timespec
	_ = unix.ClockGettime(unix.CLOCK_BOOTTIME, &b)
	_ = unix.ClockGettime(unix.CLOCK_REALTIME, &r)
	return proto.Clock{BootNs: uint64(b.Nano()), RealtimeNs: uint64(r.Nano())}
}

func run(cfg config) error {
	f, err := os.Open("/proc/self/cgroup")
	if err != nil {
		return err
	}
	self, err := selfCgroup(f)
	f.Close()
	if err != nil {
		return err
	}
	dir, err := scopeDir(cfg.scope, cfg.labHost, cgroupRoot, self)
	if err != nil {
		return err
	}
	scope, scopeID, err := openScope(dir, cfg.labHost)
	if err != nil {
		return err
	}
	defer scope.Close()

	var nsSt, userSt unix.Stat_t
	if err := unix.Stat("/proc/self/ns/pid", &nsSt); err != nil {
		return err
	}
	if err := unix.Stat("/proc/self/ns/user", &userSt); err != nil {
		return err
	}

	// A socket problem should stop us before any probe is attached.
	var srv *server
	excludeUID := uint32(noUID)
	if !cfg.dumpJSON {
		uid, err := lookupUID(cfg.agentUID)
		if err != nil {
			return fmt.Errorf("--agent-uid: %w", err)
		}
		if uid == 0 {
			return errors.New("--agent-uid must not be root: the agent's uid is excluded from capture in this pid namespace")
		}
		excludeUID = uid
		gid, err := lookupGID(cfg.socketGroup)
		if err != nil {
			return fmt.Errorf("--socket-group: %w", err)
		}
		l, err := listen(cfg.socket, gid)
		if err != nil {
			return fmt.Errorf("socket: %w", err)
		}
		defer l.Close()
		srv = &server{l: l, agentUID: uid, done: make(chan struct{})}
	}

	if err := rlimit.RemoveMemlock(); err != nil {
		slog.Warn("memlock", "err", err)
	}
	p, err := load(scope, uint32(nsSt.Ino), uint32(userSt.Ino), excludeUID, cfg.bash)
	if err != nil {
		return err
	}
	defer p.Close()

	var uts unix.Utsname
	_ = unix.Uname(&uts)
	bootID, _ := os.ReadFile("/proc/sys/kernel/random/boot_id")
	ncpu, _ := ebpf.PossibleCPU()
	hello := func() []byte {
		h := &proto.Hello{
			Proto: proto.Version, LabHost: cfg.labHost, Clock: clock(), ScopeCgroupID: scopeID,
			CaptureVersion: version, Kernel: unix.ByteSliceToString(uts.Release[:]),
			Machine: unix.ByteSliceToString(uts.Machine[:]), BootID: strings.TrimSpace(string(bootID)),
			Scope: dir, Bash: p.bashList(),
		}
		b, err := proto.Encode(h)
		if err != nil {
			panic(err) // bounded fields; cannot exceed MaxBody
		}
		return b
	}

	q := newQueue(queueBytes)
	st := &userStats{}
	push := func(c class, r proto.Record) {
		b, err := proto.Encode(r)
		if err != nil {
			st.decodeErrors.Add(1)
			return
		}
		q.push(c, b)
	}

	bashLog := func(list []proto.Bash) []any {
		out := make([]any, 0, len(list))
		for _, b := range list {
			out = append(out, map[string]any{"path": b.Path, "resolved": b.Resolved, "status": b.Status, "error": b.Error})
		}
		return out
	}
	slog.Info("started", "version", version, "scope", dir, "scope_cgroup_id", scopeID, "lab_host", cfg.labHost,
		"excluded_uid", excludeUID, "dump_json", cfg.dumpJSON, "bash", bashLog(p.bashList()))

	execRd, err := ringbuf.NewReader(p.coll.Maps["exec_rb"])
	if err != nil {
		return err
	}
	defer execRd.Close()
	lineRd, err := ringbuf.NewReader(p.coll.Maps["line_rb"])
	if err != nil {
		return err
	}
	defer lineRd.Close()

	var readers sync.WaitGroup
	readRing := func(rd *ringbuf.Reader, decode func([]byte) (proto.Record, error), n *atomic.Uint64, c class) {
		defer readers.Done()
		for {
			rec, err := rd.Read()
			if err != nil {
				if errors.Is(err, ringbuf.ErrClosed) {
					return
				}
				slog.Error("ring read", "err", err)
				time.Sleep(100 * time.Millisecond)
				continue
			}
			n.Add(1)
			r, err := decode(rec.RawSample)
			if err != nil {
				st.decodeErrors.Add(1)
				continue
			}
			push(c, r)
		}
	}
	readers.Add(2)
	go readRing(execRd, decodeExecRing, &st.execRecords, bulk)
	go readRing(lineRd, decodeLineRing, &st.lineRecords, keep)

	stats := func() *proto.Stats {
		// A replaced bash binary: hook the new file, so new shells keep sending lines.
		if added := p.rehook(cfg.bash); len(added) > 0 {
			slog.Warn("bash binary replaced; hooked the new file", "bash", bashLog(added))
		}
		cs, err := p.counters()
		if err != nil {
			slog.Error("counters", "err", err)
		}
		dropped, qbytes := q.stats()
		for _, c := range []struct {
			id uint16
			v  uint64
		}{
			{proto.CExecRecords, st.execRecords.Load()}, {proto.CLineRecords, st.lineRecords.Load()},
			{proto.CQueueDrops, dropped}, {proto.CQueueBytes, uint64(qbytes)},
			{proto.CPeerRejected, st.peerRejected.Load()}, {proto.CBusyRejected, st.busyRejected.Load()},
			{proto.CSendErrors, st.sendErrors.Load()}, {proto.CDecodeErrors, st.decodeErrors.Load()},
			{proto.CConnections, st.connections.Load()}, {proto.CHandshakeErrors, st.handshakeErrors.Load()},
			{proto.CBashHooked, p.hooked()},
		} {
			cs = append(cs, proto.Counter{ID: c.id, Value: c.v})
		}
		s := &proto.Stats{TS: clock().BootNs, NCPU: uint16(ncpu), Counters: cs}
		attrs := make([]any, 0, 2*len(cs))
		for _, c := range cs {
			attrs = append(attrs, proto.CounterNames[c.ID], c.Value)
		}
		slog.Info("stats", attrs...)
		return s
	}

	writerDone := make(chan struct{})
	if cfg.dumpJSON {
		q.push(keep, hello())
		go dumpJSON(q, writerDone)
	} else {
		srv.q, srv.st, srv.hello, srv.exclude = q, st, hello, p.exclude
		writerDone = srv.done
		go srv.acceptLoop()
		slog.Info("listening", "socket", cfg.socket, "agent_uid", srv.agentUID)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hb := time.NewTicker(heartbeatInterval)
	defer hb.Stop()
	sti := time.NewTicker(cfg.statsInterval)
	defer sti.Stop()
loop:
	for {
		select {
		case <-ctx.Done():
			break loop
		case <-hb.C:
			push(keep, &proto.Heartbeat{Clock: clock()})
		case <-sti.C:
			push(keep, stats())
		}
	}

	slog.Info("stopping")
	execRd.Close()
	lineRd.Close()
	readers.Wait()
	push(keep, stats())
	q.close()
	if srv != nil {
		srv.l.Close()
		if !srv.busy.Load() {
			return nil
		}
	}
	select {
	case <-writerDone:
	case <-time.After(drainTimeout):
		slog.Warn("queue not drained at exit")
	}
	return nil
}

// dumpJSON writes every queued frame as one JSON line on stdout (--dump-json).
func dumpJSON(q *queue, done chan struct{}) {
	defer close(done)
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()
	for {
		f, _, ok := q.pop()
		if !ok {
			return
		}
		r, err := proto.Read(bytes.NewReader(f))
		if err != nil {
			slog.Error("dump decode", "err", err)
			continue
		}
		b, err := proto.MarshalJSON(r)
		if err != nil {
			slog.Error("dump encode", "err", err)
			continue
		}
		out.Write(b)
		out.WriteByte('\n')
		out.Flush()
	}
}
