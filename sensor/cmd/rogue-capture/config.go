package main

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/user"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

const cgroupRoot = "/sys/fs/cgroup"

type config struct {
	scope         string
	labHost       bool
	socket        string
	socketGroup   string
	agentUID      string
	bash          []string
	statsInterval time.Duration
	dumpJSON      bool
	bootID        string
}

type stringList []string

func (s *stringList) String() string     { return strings.Join(*s, ",") }
func (s *stringList) Set(v string) error { *s = append(*s, v); return nil }

func parseFlags(args []string, stderr io.Writer) (config, error) {
	var c config
	var bash stringList
	var configPath string
	fs := flag.NewFlagSet("rogue-capture", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&configPath, "config", "", "settings file (sensor.toml): its scope and lab_host keys apply unless given as flags")
	fs.StringVar(&c.scope, "scope", "", "cgroup v2 subtree to capture: self (default: this process's cgroup) or cgroup:<path> under "+cgroupRoot)
	fs.BoolVar(&c.labHost, "lab-host", false, "allow host-wide capture (the root cgroup; the default scope becomes it). Lab VMs only")
	fs.StringVar(&c.socket, "socket", "/run/rogue/capture.sock", "Unix socket the agent connects to")
	fs.StringVar(&c.socketGroup, "socket-group", "rogue", "group owning the socket (mode 0660)")
	fs.StringVar(&c.agentUID, "agent-uid", "", "uid or user name of the only peer allowed on the socket (required unless --dump-json)")
	fs.Var(&bash, "bash", "bash binary for the readline and read_command uretprobes (repeatable; default /usr/bin/bash)")
	fs.DurationVar(&c.statsInterval, "stats-interval", 30*time.Second, "how often to send counters")
	fs.BoolVar(&c.dumpJSON, "dump-json", false, "debug: write records as JSON lines to stdout instead of the socket (needs --scope cgroup:<non-root>)")
	fs.StringVar(&c.bootID, "boot-id", "", "this boot's id, e.g. systemd's %b when ProcSubset=pid hides /proc/sys (default: read "+bootIDPath+")")
	if err := fs.Parse(args); err != nil {
		return c, err
	}
	if fs.NArg() > 0 {
		return c, fmt.Errorf("unexpected arguments: %q", fs.Args())
	}
	if configPath != "" {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		f, err := os.Open(configPath)
		if err != nil {
			return c, fmt.Errorf("--config: %w", err)
		}
		scope, labHost, err := readConfig(f)
		f.Close()
		if err != nil {
			return c, fmt.Errorf("--config %s: %w", configPath, err)
		}
		if !set["scope"] {
			c.scope = scope
		}
		if !set["lab-host"] {
			c.labHost = labHost
		}
	}
	if c.bootID != "" {
		id, err := normalizeBootID(c.bootID)
		if err != nil {
			return c, fmt.Errorf("--boot-id: %w", err)
		}
		c.bootID = id
	}
	c.bash = bash
	if len(c.bash) == 0 {
		c.bash = []string{"/usr/bin/bash"}
	}
	if c.statsInterval < time.Second {
		return c, errors.New("--stats-interval must be at least 1s")
	}
	if c.dumpJSON {
		if c.labHost || !strings.HasPrefix(c.scope, "cgroup:") {
			return c, errors.New("--dump-json needs an explicit --scope cgroup:<path> and no --lab-host")
		}
	} else if c.agentUID == "" {
		return c, errors.New("--agent-uid is required")
	}
	return c, nil
}

const bootIDPath = "/proc/sys/kernel/random/boot_id"

// normalizeBootID accepts a boot id with or without dashes (systemd's %b has none) and returns the dashed lowercase
// form of bootIDPath, so the id, and the session ids derived from it, do not depend on where it was read.
func normalizeBootID(s string) (string, error) {
	hex := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(s), "-", ""))
	if len(hex) != 32 || strings.Trim(hex, "0123456789abcdef") != "" {
		return "", fmt.Errorf("%q is not a boot id (32 hex digits)", s)
	}
	return hex[:8] + "-" + hex[8:12] + "-" + hex[12:16] + "-" + hex[16:20] + "-" + hex[20:], nil
}

// bootID is the --boot-id value, else the kernel's. There is no fallback: an empty id would let session ids of
// different boots collide, and the server would drop the later events as duplicates.
func bootID(given, path string) (string, error) {
	if given != "" {
		return given, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("boot id: %w (with ProcSubset=pid, pass --boot-id %%b)", err)
	}
	return normalizeBootID(string(b))
}

// readConfig reads the scope (a basic string) and lab_host (a boolean) keys of the flat sensor.toml that install.sh
// writes. Other keys belong to the agent and are skipped; escapes, multi-line values and tables are not supported.
func readConfig(r io.Reader) (scope string, labHost bool, err error) {
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		if line == "" || line[0] == '#' {
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			return "", false, fmt.Errorf("line %d: want key = value", n)
		}
		key, value = strings.TrimSpace(key), strings.TrimSpace(value)
		switch key {
		case "scope":
			rest, ok := strings.CutPrefix(value, `"`)
			end := strings.IndexByte(rest, '"')
			if !ok || end < 0 || strings.ContainsRune(rest[:end], '\\') {
				return "", false, fmt.Errorf("line %d: scope must be a plain quoted string", n)
			}
			if tail := strings.TrimSpace(rest[end+1:]); tail != "" && tail[0] != '#' {
				return "", false, fmt.Errorf("line %d: text after the scope value", n)
			}
			scope = rest[:end]
		case "lab_host":
			v, _, _ := strings.Cut(value, "#")
			switch strings.TrimSpace(v) {
			case "true":
				labHost = true
			case "false":
				labHost = false
			default:
				return "", false, fmt.Errorf("line %d: lab_host must be true or false", n)
			}
		}
	}
	return scope, labHost, sc.Err()
}

// scopeDir maps a --scope value to a directory under root. self is the cgroup of this process (from
// /proc/self/cgroup, relative to this cgroup namespace); an empty scope is self, or the root with --lab-host.
func scopeDir(spec string, labHost bool, root string, selfCgroup string) (string, error) {
	var rel string
	switch {
	case spec == "" && labHost:
		rel = "/"
	case spec == "" || spec == "self":
		rel = selfCgroup
	case strings.HasPrefix(spec, "cgroup:"):
		rel = strings.TrimPrefix(spec, "cgroup:")
	default:
		return "", fmt.Errorf("--scope %q: want self or cgroup:<path>", spec)
	}
	if !strings.HasPrefix(rel, "/") || path.Clean(rel) != rel {
		return "", fmt.Errorf("scope cgroup path %q must be absolute and clean", rel)
	}
	// A slice (user.slice, system.slice, user-1000.slice, machine.slice) groups many units or a whole host's
	// containers. The cgroup namespace root ("/") is allowed here: openScope refuses it when it is the host root.
	if !labHost && strings.HasSuffix(path.Base(rel), ".slice") {
		return "", fmt.Errorf("scope %q is a systemd slice; capturing it needs --lab-host (lab VMs only)", rel)
	}
	return filepath.Join(root, rel), nil
}

// selfCgroup reads this process's cgroup v2 path from /proc/self/cgroup ("0::<path>").
func selfCgroup(r io.Reader) (string, error) {
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		if p, ok := strings.CutPrefix(sc.Text(), "0::"); ok {
			return p, nil
		}
	}
	if err := sc.Err(); err != nil {
		return "", err
	}
	return "", errors.New("no cgroup v2 entry in /proc/self/cgroup")
}

// openScope opens and checks the scope directory: cgroup v2, and not the host's root cgroup (id 1) unless labHost.
func openScope(dir string, labHost bool) (*os.File, uint64, error) {
	var sfs unix.Statfs_t
	if err := unix.Statfs(dir, &sfs); err != nil {
		return nil, 0, fmt.Errorf("scope %s: %w", dir, err)
	}
	if sfs.Type != unix.CGROUP2_SUPER_MAGIC {
		return nil, 0, fmt.Errorf("scope %s is not a cgroup v2 directory", dir)
	}
	f, err := os.Open(dir)
	if err != nil {
		return nil, 0, err
	}
	var st unix.Stat_t
	if err := unix.Fstat(int(f.Fd()), &st); err != nil {
		f.Close()
		return nil, 0, err
	}
	if st.Ino == 1 && !labHost {
		f.Close()
		return nil, 0, fmt.Errorf("scope %s is the host's root cgroup; host-wide capture needs --lab-host (lab VMs only)", dir)
	}
	return f, st.Ino, nil
}

func lookupUID(s string) (uint32, error) {
	if n, err := strconv.ParseUint(s, 10, 32); err == nil {
		return uint32(n), nil
	}
	u, err := user.Lookup(s)
	if err != nil {
		return 0, err
	}
	n, err := strconv.ParseUint(u.Uid, 10, 32)
	return uint32(n), err
}

func lookupGID(s string) (int, error) {
	if n, err := strconv.ParseUint(s, 10, 32); err == nil {
		return int(n), nil
	}
	g, err := user.LookupGroup(s)
	if err != nil {
		return 0, err
	}
	n, err := strconv.ParseUint(g.Gid, 10, 32)
	return int(n), err
}
