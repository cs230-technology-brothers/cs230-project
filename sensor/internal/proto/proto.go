// Package proto encodes and decodes capture_proto v1, the record stream from rogue-capture to rogue-agent over a local
// Unix socket. The format is specified in docs/design/capture-proto.md; the golden frames in sensor/testdata/proto/
// pin it for the Go encoder and the Python decoder.
package proto

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
)

const (
	Version    = 1
	Magic      = "RGCP"
	HeaderSize = 8
	MaxBody    = 64 << 10
	MaxArgv    = 16384
	MaxLine    = 16384
	MaxString  = 4096
)

type Type uint16

const (
	TypeHello     Type = 1
	TypeAck       Type = 2
	TypeExec      Type = 3
	TypeExit      Type = 4
	TypeLine      Type = 5
	TypeBoundary  Type = 6
	TypeStats     Type = 7
	TypeHeartbeat Type = 8
)

var typeNames = map[Type]string{
	TypeHello: "hello", TypeAck: "ack", TypeExec: "exec", TypeExit: "exit", TypeLine: "line",
	TypeBoundary: "boundary", TypeStats: "stats", TypeHeartbeat: "heartbeat",
}

func (t Type) String() string {
	if n, ok := typeNames[t]; ok {
		return n
	}
	return fmt.Sprintf("type%d", uint16(t))
}

// Record is one decoded frame body.
type Record interface {
	Type() Type
	appendBody(b []byte) []byte
	decodeBody(r *reader)
}

// Clock pairs CLOCK_BOOTTIME (the clock of every `ts`) with CLOCK_REALTIME, sampled back to back.
type Clock struct {
	BootNs     uint64 `json:"boot_ns"`
	RealtimeNs uint64 `json:"realtime_ns"`
}

type BashStatus uint8

const (
	BashHooked         BashStatus = 0
	BashMissingSymbols BashStatus = 1
	BashError          BashStatus = 2
	BashDuplicate      BashStatus = 3
)

// Symbol bits in Bash.Symbols.
const (
	SymReadline    = 1 << 0
	SymReadCommand = 1 << 1
)

type Bash struct {
	Path     string     `json:"path"`
	Resolved string     `json:"resolved"`
	Status   BashStatus `json:"status"`
	Symbols  uint8      `json:"symbols"`
	DevMajor uint32     `json:"dev_major"`
	DevMinor uint32     `json:"dev_minor"`
	Ino      uint64     `json:"ino"`
	Error    string     `json:"error"`
}

type Hello struct {
	Proto          uint16 `json:"proto"`
	LabHost        bool   `json:"lab_host"`
	Clock          Clock  `json:"clock"`
	ScopeCgroupID  uint64 `json:"scope_cgroup_id"`
	CaptureVersion string `json:"capture_version"`
	Kernel         string `json:"kernel"`
	Machine        string `json:"machine"`
	BootID         string `json:"boot_id"`
	Scope          string `json:"scope"`
	Bash           []Bash `json:"bash"`
}

type Ack struct {
	Proto uint16 `json:"proto"`
}

type Exec struct {
	TS                uint64 `json:"ts"`
	StartNs           uint64 `json:"start_ns"`
	ParentStartNs     uint64 `json:"parent_start_ns"`
	CgroupID          uint64 `json:"cgroup_id"`
	Ino               uint64 `json:"ino"`
	Pid               uint32 `json:"pid"`
	Tgid              uint32 `json:"tgid"`
	Ppid              uint32 `json:"ppid"`
	NsTgid            uint32 `json:"ns_tgid"`
	NsSid             uint32 `json:"ns_sid"`
	UID               uint32 `json:"uid"`
	LoginUID          uint32 `json:"loginuid"`
	MntNs             uint32 `json:"mnt_ns"`
	DevMajor          uint32 `json:"dev_major"`
	DevMinor          uint32 `json:"dev_minor"`
	Argc              uint32 `json:"argc"`
	HasTTY            bool   `json:"has_tty"`
	ArgvTruncated     bool   `json:"argv_truncated"`
	PathMissing       bool   `json:"path_missing"`
	PathTruncated     bool   `json:"path_truncated"`
	FilenameTruncated bool   `json:"filename_truncated"`
	InterpTruncated   bool   `json:"interp_truncated"`
	DentryTruncated   bool   `json:"dentry_truncated"`
	Path              string `json:"path"`
	Filename          string `json:"filename"`
	Interp            string `json:"interp"`
	Dentry            string `json:"dentry"`
	// Argv is the raw argument area: each argument NUL-terminated, the last one possibly cut when ArgvTruncated.
	Argv []byte `json:"-"`
}

type Exit struct {
	TS         uint64 `json:"ts"`
	StartNs    uint64 `json:"start_ns"`
	CgroupID   uint64 `json:"cgroup_id"`
	Pid        uint32 `json:"pid"`
	Tgid       uint32 `json:"tgid"`
	Code       uint32 `json:"code"`
	Signal     uint32 `json:"signal"`
	CoreDumped bool   `json:"core_dumped"`
}

type Line struct {
	TS        uint64 `json:"ts"`
	StartNs   uint64 `json:"start_ns"`
	CgroupID  uint64 `json:"cgroup_id"`
	Pid       uint32 `json:"pid"`
	Tgid      uint32 `json:"tgid"`
	HasTTY    bool   `json:"has_tty"`
	Truncated bool   `json:"truncated"`
	Text      []byte `json:"-"`
}

type Boundary struct {
	TS       uint64 `json:"ts"`
	StartNs  uint64 `json:"start_ns"`
	CgroupID uint64 `json:"cgroup_id"`
	Pid      uint32 `json:"pid"`
	Tgid     uint32 `json:"tgid"`
	Ret      int32  `json:"ret"`
}

// Counter ids of a stats record (capture-proto.md, "Counters").
const (
	CExecSeen        uint16 = 1
	CExecInScope     uint16 = 2
	CExitSeen        uint16 = 3
	CExitInScope     uint16 = 4
	CLineSeen        uint16 = 5
	CLineInScope     uint16 = 6
	CBoundarySeen    uint16 = 7
	CBoundaryInScope uint16 = 8
	COpenExecSeen    uint16 = 9
	COpenExecInScope uint16 = 10
	CExecRingDrops   uint16 = 11
	CLineRingDrops   uint16 = 12
	CPathMiss        uint16 = 13
	CArgvTruncated   uint16 = 14
	CLineTruncated   uint16 = 15
	CSelfExcluded    uint16 = 16
	CLineReadErrors  uint16 = 17
	CExecRecords     uint16 = 32
	CLineRecords     uint16 = 33
	CQueueDrops      uint16 = 34
	CQueueBytes      uint16 = 35
	CPeerRejected    uint16 = 36
	CBusyRejected    uint16 = 37
	CSendErrors      uint16 = 38
	CDecodeErrors    uint16 = 39
	CConnections     uint16 = 40
	CHandshakeErrors uint16 = 41
	CBashHooked      uint16 = 42
)

var CounterNames = map[uint16]string{
	CExecSeen: "exec_seen", CExecInScope: "exec_in_scope", CExitSeen: "exit_seen", CExitInScope: "exit_in_scope",
	CLineSeen: "line_seen", CLineInScope: "line_in_scope", CBoundarySeen: "boundary_seen",
	CBoundaryInScope: "boundary_in_scope", COpenExecSeen: "open_exec_seen", COpenExecInScope: "open_exec_in_scope",
	CExecRingDrops: "exec_ring_drops", CLineRingDrops: "line_ring_drops", CPathMiss: "path_miss",
	CArgvTruncated: "argv_truncated", CLineTruncated: "line_truncated", CSelfExcluded: "self_excluded",
	CLineReadErrors: "line_read_errors",
	CExecRecords:    "exec_ring_records", CLineRecords: "line_ring_records", CQueueDrops: "queue_drops",
	CQueueBytes: "queue_bytes", CPeerRejected: "peer_rejected", CBusyRejected: "busy_rejected",
	CSendErrors: "send_errors", CDecodeErrors: "decode_errors", CConnections: "connections",
	CHandshakeErrors: "handshake_errors", CBashHooked: "bash_hooked",
}

type Counter struct {
	ID    uint16 `json:"id"`
	Value uint64 `json:"value"`
}

// Stats carries cumulative counters since capture start, summed over CPUs (NCPU says over how many).
type Stats struct {
	TS       uint64    `json:"ts"`
	NCPU     uint16    `json:"ncpu"`
	Counters []Counter `json:"counters"`
}

type Heartbeat struct {
	Clock Clock `json:"clock"`
}

// Unknown is a frame of a type this decoder does not know; v1 readers skip it.
type Unknown struct {
	T    Type
	Body []byte
}

func (*Hello) Type() Type     { return TypeHello }
func (*Ack) Type() Type       { return TypeAck }
func (*Exec) Type() Type      { return TypeExec }
func (*Exit) Type() Type      { return TypeExit }
func (*Line) Type() Type      { return TypeLine }
func (*Boundary) Type() Type  { return TypeBoundary }
func (*Stats) Type() Type     { return TypeStats }
func (*Heartbeat) Type() Type { return TypeHeartbeat }
func (u *Unknown) Type() Type { return u.T }

// Flag bits.
const (
	execHasTTY = 1 << iota
	execArgvTrunc
	execPathMissing
	execPathTrunc
	execFilenameTrunc
	execInterpTrunc
	execDentryTrunc
)

const (
	lineHasTTY = 1 << iota
	lineTrunc
)

const (
	exitCore     = 1
	helloLabHost = 1
)

func bit(v bool, b uint32) uint32 {
	if v {
		return b
	}
	return 0
}

var le = binary.LittleEndian

func putStr(b []byte, s string) []byte {
	if len(s) > MaxString {
		s = s[:MaxString]
	}
	b = le.AppendUint16(b, uint16(len(s)))
	return append(b, s...)
}

func putBlob(b, s []byte) []byte {
	b = le.AppendUint32(b, uint32(len(s)))
	return append(b, s...)
}

func (h *Hello) appendBody(b []byte) []byte {
	b = append(b, Magic...)
	b = le.AppendUint16(b, h.Proto)
	b = le.AppendUint16(b, uint16(bit(h.LabHost, helloLabHost)))
	b = le.AppendUint64(b, h.Clock.BootNs)
	b = le.AppendUint64(b, h.Clock.RealtimeNs)
	b = le.AppendUint64(b, h.ScopeCgroupID)
	for _, s := range []string{h.CaptureVersion, h.Kernel, h.Machine, h.BootID, h.Scope} {
		b = putStr(b, s)
	}
	b = le.AppendUint16(b, uint16(len(h.Bash)))
	for _, x := range h.Bash {
		b = append(b, byte(x.Status), x.Symbols)
		b = le.AppendUint32(b, x.DevMajor)
		b = le.AppendUint32(b, x.DevMinor)
		b = le.AppendUint64(b, x.Ino)
		b = putStr(b, x.Path)
		b = putStr(b, x.Resolved)
		b = putStr(b, x.Error)
	}
	return b
}

func (a *Ack) appendBody(b []byte) []byte {
	b = append(b, Magic...)
	b = le.AppendUint16(b, a.Proto)
	return le.AppendUint16(b, 0)
}

func (e *Exec) appendBody(b []byte) []byte {
	for _, v := range []uint64{e.TS, e.StartNs, e.ParentStartNs, e.CgroupID, e.Ino} {
		b = le.AppendUint64(b, v)
	}
	for _, v := range []uint32{e.Pid, e.Tgid, e.Ppid, e.NsTgid, e.NsSid, e.UID, e.LoginUID, e.MntNs, e.DevMajor, e.DevMinor, e.Argc} {
		b = le.AppendUint32(b, v)
	}
	flags := bit(e.HasTTY, execHasTTY) | bit(e.ArgvTruncated, execArgvTrunc) | bit(e.PathMissing, execPathMissing) |
		bit(e.PathTruncated, execPathTrunc) | bit(e.FilenameTruncated, execFilenameTrunc) |
		bit(e.InterpTruncated, execInterpTrunc) | bit(e.DentryTruncated, execDentryTrunc)
	b = le.AppendUint32(b, flags)
	for _, s := range []string{e.Path, e.Filename, e.Interp, e.Dentry} {
		b = putStr(b, s)
	}
	return putBlob(b, e.Argv)
}

func (e *Exit) appendBody(b []byte) []byte {
	for _, v := range []uint64{e.TS, e.StartNs, e.CgroupID} {
		b = le.AppendUint64(b, v)
	}
	for _, v := range []uint32{e.Pid, e.Tgid, e.Code, e.Signal, bit(e.CoreDumped, exitCore)} {
		b = le.AppendUint32(b, v)
	}
	return b
}

func (l *Line) appendBody(b []byte) []byte {
	for _, v := range []uint64{l.TS, l.StartNs, l.CgroupID} {
		b = le.AppendUint64(b, v)
	}
	for _, v := range []uint32{l.Pid, l.Tgid, bit(l.HasTTY, lineHasTTY) | bit(l.Truncated, lineTrunc)} {
		b = le.AppendUint32(b, v)
	}
	return putBlob(b, l.Text)
}

func (x *Boundary) appendBody(b []byte) []byte {
	for _, v := range []uint64{x.TS, x.StartNs, x.CgroupID} {
		b = le.AppendUint64(b, v)
	}
	for _, v := range []uint32{x.Pid, x.Tgid, uint32(x.Ret), 0} {
		b = le.AppendUint32(b, v)
	}
	return b
}

func (s *Stats) appendBody(b []byte) []byte {
	b = le.AppendUint64(b, s.TS)
	b = le.AppendUint16(b, s.NCPU)
	b = le.AppendUint16(b, uint16(len(s.Counters)))
	for _, c := range s.Counters {
		b = le.AppendUint16(b, c.ID)
		b = le.AppendUint64(b, c.Value)
	}
	return b
}

func (h *Heartbeat) appendBody(b []byte) []byte {
	b = le.AppendUint64(b, h.Clock.BootNs)
	return le.AppendUint64(b, h.Clock.RealtimeNs)
}

func (u *Unknown) appendBody(b []byte) []byte { return append(b, u.Body...) }

// Append appends the frame of r (header and body) to b.
func Append(b []byte, r Record) ([]byte, error) {
	start := len(b)
	b = append(b, make([]byte, HeaderSize)...)
	b = r.appendBody(b)
	n := len(b) - start - HeaderSize
	if n > MaxBody {
		return b[:start], fmt.Errorf("%s body of %d bytes exceeds %d", r.Type(), n, MaxBody)
	}
	le.PutUint32(b[start:], uint32(n))
	le.PutUint16(b[start+4:], uint16(r.Type()))
	le.PutUint16(b[start+6:], 0)
	return b, nil
}

// Encode returns the frame of r.
func Encode(r Record) ([]byte, error) { return Append(nil, r) }

type reader struct {
	b   []byte
	err error
}

func (r *reader) take(n int) []byte {
	if r.err != nil {
		return nil
	}
	if n > len(r.b) {
		r.err = io.ErrUnexpectedEOF
		return nil
	}
	v := r.b[:n:n]
	r.b = r.b[n:]
	return v
}

func (r *reader) u8() uint8 {
	if v := r.take(1); v != nil {
		return v[0]
	}
	return 0
}

func (r *reader) u16() uint16 {
	if v := r.take(2); v != nil {
		return le.Uint16(v)
	}
	return 0
}

func (r *reader) u32() uint32 {
	if v := r.take(4); v != nil {
		return le.Uint32(v)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if v := r.take(8); v != nil {
		return le.Uint64(v)
	}
	return 0
}

func (r *reader) str() string {
	n := int(r.u16())
	if n > MaxString && r.err == nil {
		r.err = fmt.Errorf("string of %d bytes exceeds %d", n, MaxString)
	}
	return string(r.take(n))
}

func (r *reader) blob(max int) []byte {
	n := r.u32()
	if int64(n) > int64(max) && r.err == nil {
		r.err = fmt.Errorf("blob of %d bytes exceeds %d", n, max)
		return nil
	}
	return bytes.Clone(r.take(int(n)))
}

func (r *reader) magic() {
	if m := r.take(len(Magic)); r.err == nil && string(m) != Magic {
		r.err = errors.New("bad magic")
	}
}

func (h *Hello) decodeBody(r *reader) {
	r.magic()
	h.Proto = r.u16()
	h.LabHost = r.u16()&helloLabHost != 0
	h.Clock = Clock{r.u64(), r.u64()}
	h.ScopeCgroupID = r.u64()
	h.CaptureVersion, h.Kernel, h.Machine, h.BootID, h.Scope = r.str(), r.str(), r.str(), r.str(), r.str()
	n := int(r.u16())
	for i := 0; i < n && r.err == nil; i++ {
		x := Bash{Status: BashStatus(r.u8()), Symbols: r.u8(), DevMajor: r.u32(), DevMinor: r.u32(), Ino: r.u64()}
		x.Path, x.Resolved, x.Error = r.str(), r.str(), r.str()
		h.Bash = append(h.Bash, x)
	}
}

func (a *Ack) decodeBody(r *reader) {
	r.magic()
	a.Proto = r.u16()
	r.u16()
}

func (e *Exec) decodeBody(r *reader) {
	e.TS, e.StartNs, e.ParentStartNs, e.CgroupID, e.Ino = r.u64(), r.u64(), r.u64(), r.u64(), r.u64()
	e.Pid, e.Tgid, e.Ppid, e.NsTgid, e.NsSid, e.UID = r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32()
	e.LoginUID, e.MntNs, e.DevMajor, e.DevMinor, e.Argc = r.u32(), r.u32(), r.u32(), r.u32(), r.u32()
	f := r.u32()
	e.HasTTY, e.ArgvTruncated, e.PathMissing = f&execHasTTY != 0, f&execArgvTrunc != 0, f&execPathMissing != 0
	e.PathTruncated, e.FilenameTruncated = f&execPathTrunc != 0, f&execFilenameTrunc != 0
	e.InterpTruncated, e.DentryTruncated = f&execInterpTrunc != 0, f&execDentryTrunc != 0
	e.Path, e.Filename, e.Interp, e.Dentry = r.str(), r.str(), r.str(), r.str()
	e.Argv = r.blob(MaxArgv)
}

func (e *Exit) decodeBody(r *reader) {
	e.TS, e.StartNs, e.CgroupID = r.u64(), r.u64(), r.u64()
	e.Pid, e.Tgid, e.Code, e.Signal = r.u32(), r.u32(), r.u32(), r.u32()
	e.CoreDumped = r.u32()&exitCore != 0
}

func (l *Line) decodeBody(r *reader) {
	l.TS, l.StartNs, l.CgroupID = r.u64(), r.u64(), r.u64()
	l.Pid, l.Tgid = r.u32(), r.u32()
	f := r.u32()
	l.HasTTY, l.Truncated = f&lineHasTTY != 0, f&lineTrunc != 0
	l.Text = r.blob(MaxLine)
}

func (x *Boundary) decodeBody(r *reader) {
	x.TS, x.StartNs, x.CgroupID = r.u64(), r.u64(), r.u64()
	x.Pid, x.Tgid, x.Ret = r.u32(), r.u32(), int32(r.u32())
	r.u32()
}

func (s *Stats) decodeBody(r *reader) {
	s.TS = r.u64()
	s.NCPU = r.u16()
	n := int(r.u16())
	for i := 0; i < n && r.err == nil; i++ {
		s.Counters = append(s.Counters, Counter{r.u16(), r.u64()})
	}
}

func (h *Heartbeat) decodeBody(r *reader) { h.Clock = Clock{r.u64(), r.u64()} }

func (u *Unknown) decodeBody(r *reader) { u.Body = bytes.Clone(r.take(len(r.b))) }

func newRecord(t Type) Record {
	switch t {
	case TypeHello:
		return &Hello{}
	case TypeAck:
		return &Ack{}
	case TypeExec:
		return &Exec{}
	case TypeExit:
		return &Exit{}
	case TypeLine:
		return &Line{}
	case TypeBoundary:
		return &Boundary{}
	case TypeStats:
		return &Stats{}
	case TypeHeartbeat:
		return &Heartbeat{}
	}
	return &Unknown{T: t}
}

// DecodeBody decodes the body of a frame of type t; the body must be consumed exactly.
func DecodeBody(t Type, body []byte) (Record, error) {
	rec := newRecord(t)
	r := &reader{b: body}
	rec.decodeBody(r)
	if r.err == nil && len(r.b) != 0 {
		r.err = fmt.Errorf("%d trailing bytes", len(r.b))
	}
	if r.err != nil {
		return nil, fmt.Errorf("decode %s: %w", t, r.err)
	}
	return rec, nil
}

// ParseHeader validates a frame header and returns the body length and type.
func ParseHeader(h []byte) (int, Type, error) {
	n := le.Uint32(h)
	if n > MaxBody {
		return 0, 0, fmt.Errorf("frame body of %d bytes exceeds %d", n, MaxBody)
	}
	if le.Uint16(h[6:]) != 0 {
		return 0, 0, errors.New("reserved header bits set")
	}
	return int(n), Type(le.Uint16(h[4:])), nil
}

// Read reads one frame from r.
func Read(r io.Reader) (Record, error) {
	var h [HeaderSize]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return nil, err
	}
	n, t, err := ParseHeader(h[:])
	if err != nil {
		return nil, err
	}
	body := make([]byte, n)
	if _, err := io.ReadFull(r, body); err != nil {
		return nil, io.ErrUnexpectedEOF
	}
	return DecodeBody(t, body)
}

// SplitArgv splits the raw argument area into arguments (the last NUL is optional when truncated).
func SplitArgv(b []byte) []string {
	if len(b) == 0 {
		return []string{}
	}
	b = bytes.TrimSuffix(b, []byte{0})
	parts := bytes.Split(b, []byte{0})
	out := make([]string, len(parts))
	for i, p := range parts {
		out[i] = string(p)
	}
	return out
}

// MarshalJSON renders a record as one JSON object with a "type" key (the --dump-json and fixture format).
func MarshalJSON(r Record) ([]byte, error) {
	switch v := r.(type) {
	case *Exec:
		type alias Exec
		return json.Marshal(struct {
			Type string `json:"type"`
			*alias
			Argv []string `json:"argv"`
		}{"exec", (*alias)(v), SplitArgv(v.Argv)})
	case *Line:
		type alias Line
		return json.Marshal(struct {
			Type string `json:"type"`
			*alias
			Text string `json:"text"`
		}{"line", (*alias)(v), string(v.Text)})
	case *Stats:
		named := make(map[string]uint64, len(v.Counters))
		for _, c := range v.Counters {
			name, ok := CounterNames[c.ID]
			if !ok {
				name = fmt.Sprintf("counter%d", c.ID)
			}
			named[name] = c.Value
		}
		return json.Marshal(struct {
			Type     string            `json:"type"`
			TS       uint64            `json:"ts"`
			NCPU     uint16            `json:"ncpu"`
			Counters map[string]uint64 `json:"counters"`
		}{"stats", v.TS, v.NCPU, named})
	case *Unknown:
		return json.Marshal(map[string]any{"type": v.T.String(), "len": len(v.Body)})
	}
	b, err := json.Marshal(r)
	if err != nil {
		return nil, err
	}
	// Splice "type" in front of the record's own fields.
	head := fmt.Appendf(nil, `{"type":%q`, r.Type().String())
	if len(b) > 2 {
		head = append(head, ',')
	}
	return append(head, b[1:]...), nil
}
