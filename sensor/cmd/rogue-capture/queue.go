package main

import (
	"sync"
)

// queue is a bounded FIFO of encoded frames. When full it drops the oldest frames and counts them, so memory stays
// bounded while no agent is connected or the agent is slow.
type queue struct {
	mu      sync.Mutex
	cond    *sync.Cond
	frames  [][]byte
	bytes   int
	max     int
	dropped uint64
	closed  bool
}

func newQueue(max int) *queue {
	q := &queue{max: max}
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (q *queue) push(f []byte) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed || len(f) > q.max {
		q.dropped++
		return
	}
	for len(q.frames) > 0 && q.bytes+len(f) > q.max {
		q.bytes -= len(q.frames[0])
		q.frames[0] = nil
		q.frames = q.frames[1:]
		q.dropped++
	}
	q.frames = append(q.frames, f)
	q.bytes += len(f)
	q.cond.Signal()
}

// pop blocks for the next frame; it returns false once the queue is closed and empty.
func (q *queue) pop() ([]byte, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for len(q.frames) == 0 && !q.closed {
		q.cond.Wait()
	}
	if len(q.frames) == 0 {
		return nil, false
	}
	f := q.frames[0]
	q.frames[0] = nil
	q.frames = q.frames[1:]
	q.bytes -= len(f)
	return f, true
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
