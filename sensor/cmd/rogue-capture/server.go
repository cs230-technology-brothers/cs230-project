package main

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sys/unix"

	"rogue/sensor/internal/proto"
)

const (
	handshakeTimeout = 5 * time.Second
	writeTimeout     = 10 * time.Second
)

// listen creates the socket with mode 0660 in group gid. A stale socket at the path is replaced; any other file is
// an error.
func listen(path string, gid int) (*net.UnixListener, error) {
	dir := filepath.Dir(path)
	if _, err := os.Stat(dir); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(dir, 0o750); err != nil {
			return nil, err
		}
		if err := os.Chown(dir, -1, gid); err != nil {
			return nil, err
		}
	}
	if fi, err := os.Lstat(path); err == nil {
		if fi.Mode()&os.ModeSocket == 0 {
			return nil, fmt.Errorf("%s exists and is not a socket", path)
		}
		if err := os.Remove(path); err != nil {
			return nil, err
		}
	}
	old := unix.Umask(0o117)
	l, err := net.ListenUnix("unix", &net.UnixAddr{Name: path, Net: "unix"})
	unix.Umask(old)
	if err != nil {
		return nil, err
	}
	l.SetUnlinkOnClose(true)
	if err := os.Chown(path, -1, gid); err != nil {
		l.Close()
		return nil, err
	}
	if err := os.Chmod(path, 0o660); err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}

func peerCred(c *net.UnixConn) (*unix.Ucred, error) {
	raw, err := c.SyscallConn()
	if err != nil {
		return nil, err
	}
	var cred *unix.Ucred
	var cerr error
	if err := raw.Control(func(fd uintptr) {
		cred, cerr = unix.GetsockoptUcred(int(fd), unix.SOL_SOCKET, unix.SO_PEERCRED)
	}); err != nil {
		return nil, err
	}
	return cred, cerr
}

// handshake sends hello, reads exactly one ack frame and then shuts down the read side: nothing else is ever read.
func handshake(c *net.UnixConn, hello []byte) error {
	_ = c.SetDeadline(time.Now().Add(handshakeTimeout))
	if _, err := c.Write(hello); err != nil {
		return err
	}
	var h [proto.HeaderSize]byte
	if _, err := io.ReadFull(c, h[:]); err != nil {
		return err
	}
	n, t, err := proto.ParseHeader(h[:])
	if err != nil {
		return err
	}
	if t != proto.TypeAck || n != 8 {
		return fmt.Errorf("want an ack frame, got %s of %d bytes", t, n)
	}
	body := make([]byte, n)
	if _, err := io.ReadFull(c, body); err != nil {
		return err
	}
	rec, err := proto.DecodeBody(t, body)
	if err != nil {
		return err
	}
	if v := rec.(*proto.Ack).Proto; v != proto.Version {
		return fmt.Errorf("agent speaks capture_proto %d, want %d", v, proto.Version)
	}
	_ = c.SetDeadline(time.Time{})
	return c.CloseRead()
}

type server struct {
	l        *net.UnixListener
	agentUID uint32
	q        *queue
	st       *userStats
	hello    func() []byte
	exclude  func(tgid uint32, on bool) error
	busy     atomic.Bool
	done     chan struct{}
	drained  sync.Once
}

// acceptLoop serves one agent at a time; it returns when the listener is closed.
func (s *server) acceptLoop() {
	for {
		c, err := s.l.AcceptUnix()
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return
			}
			slog.Error("accept", "err", err)
			time.Sleep(100 * time.Millisecond)
			continue
		}
		cred, err := peerCred(c)
		if err != nil || cred.Uid != s.agentUID {
			s.st.peerRejected.Add(1)
			uid := int64(-1)
			if cred != nil {
				uid = int64(cred.Uid)
			}
			slog.Warn("peer rejected", "uid", uid)
			c.Close()
			continue
		}
		if !s.busy.CompareAndSwap(false, true) {
			s.st.busyRejected.Add(1)
			slog.Warn("second agent connection rejected")
			c.Close()
			continue
		}
		go s.serve(c, uint32(cred.Pid))
	}
}

func (s *server) serve(c *net.UnixConn, pid uint32) {
	defer s.busy.Store(false)
	defer c.Close()
	if err := handshake(c, s.hello()); err != nil {
		s.st.handshakeErrors.Add(1)
		slog.Warn("handshake failed", "err", err)
		return
	}
	if err := s.exclude(pid, true); err != nil {
		slog.Error("exclude agent", "err", err)
	}
	defer func() {
		if err := s.exclude(pid, false); err != nil {
			slog.Error("unexclude agent", "err", err)
		}
	}()
	s.st.connections.Add(1)
	slog.Info("agent connected", "pid", pid)
	for {
		f, cls, ok := s.q.pop()
		if !ok {
			s.drained.Do(func() { close(s.done) })
			return
		}
		_ = c.SetWriteDeadline(time.Now().Add(writeTimeout))
		if _, err := c.Write(f); err != nil {
			s.q.unpop(cls, f) // the next agent connection gets it whole
			s.st.sendErrors.Add(1)
			slog.Warn("agent gone", "err", err)
			return
		}
	}
}
