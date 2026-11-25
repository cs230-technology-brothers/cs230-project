// Command capture-peek is a debug and test reader for the rogue-capture socket: it connects, checks the hello,
// acknowledges capture_proto v1 and prints records as JSON lines. Lab hosts only; it prints command text.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"net"
	"os"
	"time"

	"rogue/sensor/internal/proto"
)

func main() {
	socket := flag.String("socket", "/run/rogue/capture.sock", "capture socket")
	n := flag.Int("n", 0, "stop after this many records (0: no limit)")
	match := flag.String("match", "", "stop after an exec argv or line text containing this")
	timeout := flag.Duration("timeout", 30*time.Second, "give up after this long")
	flag.Parse()
	if err := run(*socket, *n, *match, *timeout); err != nil {
		fmt.Fprintln(os.Stderr, "capture-peek:", err)
		os.Exit(1)
	}
}

func run(socket string, n int, match string, timeout time.Duration) error {
	c, err := net.Dial("unix", socket)
	if err != nil {
		return err
	}
	defer c.Close()
	_ = c.SetDeadline(time.Now().Add(timeout))
	first, err := proto.Read(c)
	if err != nil {
		return fmt.Errorf("hello: %w", err)
	}
	hello, ok := first.(*proto.Hello)
	if !ok || hello.Proto != proto.Version {
		return fmt.Errorf("want hello v%d, got %s", proto.Version, first.Type())
	}
	ack, _ := proto.Encode(&proto.Ack{Proto: proto.Version})
	if _, err := c.Write(ack); err != nil {
		return err
	}
	for i := 0; ; i++ {
		b, err := proto.MarshalJSON(first)
		if err != nil {
			return err
		}
		fmt.Printf("%s\n", b)
		if n > 0 && i+1 >= n {
			return nil
		}
		if match != "" {
			switch r := first.(type) {
			case *proto.Exec:
				// Our own exec (queued before we connected) carries the -match argument.
				if int(r.NsTgid) != os.Getpid() && bytes.Contains(r.Argv, []byte(match)) {
					return nil
				}
			case *proto.Line:
				if bytes.Contains(r.Text, []byte(match)) {
					return nil
				}
			}
		}
		if first, err = proto.Read(c); err != nil {
			return err
		}
	}
}
