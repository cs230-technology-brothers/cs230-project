package main

import (
	"sync"
)

// class says which frames a full queue evicts first: bulk (exec ring: execs and exits) before keep (line ring
// frames, hello, heartbeats and stats), so an exec flood or a slow agent cannot push out typed lines and boundaries.
type class int

const (
	keep class = iota
	bulk
)

type entry struct {
	seq uint64
	f   []byte
}

// queue is a bounded FIFO of encoded frames. When full it drops the oldest bulk frames, then the oldest keep frames,
// and counts them, so memory stays bounded while no agent is connected or the agent is slow. Frames leave in push
// order across both classes.
type queue struct {
	mu      sync.Mutex
	cond    *sync.Cond
	fifo    [2][]entry
	seq     uint64
	bytes   int
	max     int
	dropped uint64
	closed  bool
}

func newQueue(max int) *queue {
	q := &queue{max: max, seq: 1 << 62} // room below for frames put back by unpop
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (q *queue) drop(c class) {
	q.bytes -= len(q.fifo[c][0].f)
	q.fifo[c][0] = entry{}
	q.fifo[c] = q.fifo[c][1:]
	q.dropped++
}

func (q *queue) push(c class, f []byte) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed || len(f) > q.max {
		q.dropped++
		return
	}
	for q.bytes+len(f) > q.max {
		switch {
		case len(q.fifo[bulk]) > 0:
			q.drop(bulk)
		case c == keep:
			q.drop(keep)
		default: // a bulk frame never evicts a keep frame
			q.dropped++
			return
		}
	}
	q.seq++
	q.fifo[c] = append(q.fifo[c], entry{q.seq, f})
	q.bytes += len(f)
	q.cond.Signal()
}

// pop blocks for the next frame; it returns false once the queue is closed and empty.
func (q *queue) pop() ([]byte, class, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for len(q.fifo[keep])+len(q.fifo[bulk]) == 0 && !q.closed {
		q.cond.Wait()
	}
	c := keep
	switch {
	case len(q.fifo[keep]) == 0 && len(q.fifo[bulk]) == 0:
		return nil, keep, false
	case len(q.fifo[keep]) == 0 || len(q.fifo[bulk]) > 0 && q.fifo[bulk][0].seq < q.fifo[keep][0].seq:
		c = bulk
	}
	e := q.fifo[c][0]
	q.fifo[c][0] = entry{}
	q.fifo[c] = q.fifo[c][1:]
	q.bytes -= len(e.f)
	return e.f, c, true
}

// unpop puts back at the head a frame that could not be written, so a lost agent connection loses no frame.
func (q *queue) unpop(c class, f []byte) {
	q.mu.Lock()
	defer q.mu.Unlock()
	seq := q.seq
	for _, fifo := range q.fifo {
		if len(fifo) > 0 && fifo[0].seq <= seq {
			seq = fifo[0].seq - 1
		}
	}
	q.fifo[c] = append([]entry{{seq, f}}, q.fifo[c]...)
	q.bytes += len(f)
	for q.bytes > q.max && len(q.fifo[bulk]) > 0 {
		q.drop(bulk)
	}
	q.cond.Signal()
}

func (q *queue) close() {
	q.mu.Lock()
	q.closed = true
	q.mu.Unlock()
	q.cond.Broadcast()
}

func (q *queue) stats() (dropped uint64, bytes int) {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.dropped, q.bytes
}
