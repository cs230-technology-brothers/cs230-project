// SPDX-License-Identifier: GPL-2.0
// rogue-capture: exec, exit, exec path and bash readline/read_command capture, scoped in-kernel to one cgroup v2
// subtree, with the capture and agent processes excluded. Records here are the kernel-to-capture ABI; the wire format
// to the agent is capture_proto (docs/design/capture-proto.md).
//go:build ignore

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>

char LICENSE[] SEC("license") = "GPL";

#define ARGV_MAX 16384
#define LINE_MAX 16384
#define PATH_LEN 512
#define NAME_LEN 256
#define FMODE_EXEC_BIT 0x20
#define ENAMETOOLONG 36

enum rec_type { REC_EXEC = 1, REC_EXIT = 2, REC_LINE = 3, REC_BOUNDARY = 4 };

enum exec_flag {
	EF_HAS_TTY = 1 << 0,
	EF_ARGV_TRUNC = 1 << 1,
	EF_PATH_MISSING = 1 << 2,
	EF_PATH_TRUNC = 1 << 3,
	EF_FILENAME_TRUNC = 1 << 4,
	EF_INTERP_TRUNC = 1 << 5,
	EF_DENTRY_TRUNC = 1 << 6,
};

enum line_flag { LF_HAS_TTY = 1 << 0, LF_TRUNC = 1 << 1 };

// Order matches the capture_proto counter ids 1..17.
enum stat_idx {
	ST_EXEC_SEEN,
	ST_EXEC_IN,
	ST_EXIT_SEEN,
	ST_EXIT_IN,
	ST_LINE_SEEN,
	ST_LINE_IN,
	ST_BOUNDARY_SEEN,
	ST_BOUNDARY_IN,
	ST_OPEN_EXEC_SEEN,
	ST_OPEN_EXEC_IN,
	ST_EXEC_RING_DROPS,
	ST_LINE_RING_DROPS,
	ST_PATH_MISS,
	ST_ARGV_TRUNC,
	ST_LINE_TRUNC,
	ST_SELF_EXCLUDED,
	ST_LINE_READ_ERRORS,
	ST_MAX,
};

struct exec_hdr {
	u32 type;
	u32 flags;
	u64 ts;
	u64 start_ns;
	u64 parent_start_ns;
	u64 cgroup_id;
	u64 ino;
	u32 pid;
	u32 tgid;
	u32 ppid;
	u32 ns_tgid;
	u32 ns_sid;
	u32 uid;
	u32 loginuid;
	u32 mnt_ns;
	u32 dev;
	u32 argc;
	u32 argv_len;
	u32 pad;
};

// Sent with bpf_ringbuf_output, cut after argv_len bytes of argv.
struct exec_event {
	struct exec_hdr h;
	char path[PATH_LEN];
	char filename[PATH_LEN];
	char interp[PATH_LEN];
	char dentry[NAME_LEN];
	char argv[ARGV_MAX];
};

struct exit_event {
	u32 type;
	u32 flags;
	u64 ts;
	u64 start_ns;
	u64 cgroup_id;
	u32 pid;
	u32 tgid;
	u32 exit_code;
	u32 pad;
};

// A boundary is a bare line_hdr with ret set.
struct line_hdr {
	u32 type;
	u32 flags;
	u64 ts;
	u64 start_ns;
	u64 cgroup_id;
	u32 pid;
	u32 tgid;
	u32 len;
	s32 ret;
};

struct line_event {
	struct line_hdr h;
	// One byte past LINE_MAX and the NUL: a line of exactly LINE_MAX bytes is not truncated.
	char line[LINE_MAX + 2];
};

struct path_val {
	s32 rc;
	char p[PATH_LEN];
};

const struct exec_hdr *unused_exec_hdr __attribute__((unused));
const struct exit_event *unused_exit __attribute__((unused));
const struct line_hdr *unused_line_hdr __attribute__((unused));

// The pid namespace of rogue-capture (its /proc/self/ns/pid inode): excluded tgids are pid numbers in it. User space
// cannot read its nesting level (NSpid only lists levels visible from the procfs mount), so the BPF side finds it.
volatile const u32 cap_pidns_inum = 0;
#define MAX_PIDNS_LEVEL 8
// The agent's uid (init user namespace): every task with this real uid in rogue-capture's own pid and user namespace
// is excluded, not only the connected agent. A container user with the same number (postgres images use 999, as
// `useradd --system` may) lives in another pid namespace and stays in scope.
#define NO_UID 0xffffffff
volatile const u32 excluded_uid = NO_UID;
volatile const u32 cap_userns_inum = 0;

struct {
	__uint(type, BPF_MAP_TYPE_CGROUP_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, u32);
} scope SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 16);
	__type(key, u32);
	__type(value, u8);
} excluded SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 8 << 20);
} exec_rb SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 2 << 20);
} line_rb SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, ST_MAX);
	__type(key, u32);
	__type(value, u64);
} stats SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_LRU_HASH);
	__uint(max_entries, 4096);
	__type(key, u64);
	__type(value, struct path_val);
} exec_paths SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct path_val);
} path_scratch SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct exec_event);
} exec_scratch SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct line_event);
} line_scratch SEC(".maps");

// task_struct.loginuid exists only with CONFIG_AUDITSYSCALL. Read it through this flavor so the object compiles
// against a vmlinux.h without it and loads on such a kernel, where the login uid is unset (-1, as audit_get_loginuid
// returns when it is not set).
struct task_struct___audit {
	kuid_t loginuid;
} __attribute__((preserve_access_index));

static __always_inline u32 task_loginuid(struct task_struct *task)
{
	struct task_struct___audit *t = (void *)task;

	if (!bpf_core_field_exists(t->loginuid))
		return (u32)-1;
	return BPF_CORE_READ(t, loginuid.val);
}

static __always_inline void count(u32 idx)
{
	u64 *v = bpf_map_lookup_elem(&stats, &idx);
	if (v)
		(*v)++;
}

// The task's tgid as seen from rogue-capture's pid namespace, or 0 when the task is not visible there.
static __always_inline u32 tgid_in_capture_ns(struct task_struct *task)
{
	struct pid *pid = BPF_CORE_READ(task, group_leader, thread_pid);
	struct upid up = {};
	u32 level;

	if (!pid)
		return 0;
	level = BPF_CORE_READ(pid, level);
	for (u32 i = 0; i < MAX_PIDNS_LEVEL; i++) {
		if (i > level)
			return 0;
		bpf_core_read(&up, sizeof(up), &pid->numbers[i]);
		if (BPF_CORE_READ(up.ns, ns.inum) == cap_pidns_inum)
			return up.nr;
	}
	return 0;
}

// Whether the task's own (innermost) pid namespace and its user namespace are rogue-capture's.
static __always_inline bool in_capture_ns(struct task_struct *task)
{
	struct pid *pid = BPF_CORE_READ(task, group_leader, thread_pid);
	struct upid up = {};
	u32 level;

	if (!pid)
		return false;
	level = BPF_CORE_READ(pid, level);
	if (level >= MAX_PIDNS_LEVEL)
		return false;
	bpf_core_read(&up, sizeof(up), &pid->numbers[level]);
	if (BPF_CORE_READ(up.ns, ns.inum) != cap_pidns_inum)
		return false;
	return BPF_CORE_READ(task, cred, user_ns, ns.inum) == cap_userns_inum;
}

// In the scope cgroup subtree, and not rogue-capture, its connected agent or the agent's user.
static __always_inline bool in_scope(struct task_struct *task)
{
	u32 tgid;

	if (bpf_current_task_under_cgroup(&scope, 0) != 1)
		return false;
	if (excluded_uid != NO_UID && (u32)bpf_get_current_uid_gid() == excluded_uid && in_capture_ns(task)) {
		count(ST_SELF_EXCLUDED);
		return false;
	}
	tgid = tgid_in_capture_ns(task);
	if (tgid && bpf_map_lookup_elem(&excluded, &tgid)) {
		count(ST_SELF_EXCLUDED);
		return false;
	}
	return true;
}

// pid number as seen in the pid's own (innermost) namespace.
static __always_inline u32 pid_nr_inner(struct pid *pid)
{
	u32 level, nr = 0;

	if (!pid)
		return 0;
	level = BPF_CORE_READ(pid, level);
	bpf_core_read(&nr, sizeof(nr), &pid->numbers[level & 31].nr);
	return nr;
}

static __always_inline bool has_tty(struct task_struct *task)
{
	return BPF_CORE_READ(task, signal, tty) != NULL;
}

SEC("fentry/security_file_open")
int BPF_PROG(on_file_open, struct file *file)
{
	struct path_val *pv;
	u32 zero = 0;
	u64 key = (u64)file;

	// do_open_execat opens with __FMODE_EXEC in the open flags; 6.17's OPEN_FMODE no longer copies it into f_mode.
	if (!(BPF_CORE_READ(file, f_flags) & FMODE_EXEC_BIT))
		return 0;
	count(ST_OPEN_EXEC_SEEN);
	if (!in_scope((struct task_struct *)bpf_get_current_task()))
		return 0;
	count(ST_OPEN_EXEC_IN);
	pv = bpf_map_lookup_elem(&path_scratch, &zero);
	if (!pv)
		return 0;
	pv->rc = bpf_d_path(&file->f_path, pv->p, sizeof(pv->p));
	// Keyed by struct file: the ELF interpreter (ld.so) and a script's interpreter are exec-opened too.
	bpf_map_update_elem(&exec_paths, &key, pv, BPF_ANY);
	return 0;
}

SEC("tp_btf/sched_process_exec")
int BPF_PROG(on_exec, struct task_struct *task, pid_t old_pid, struct linux_binprm *bprm)
{
	struct exec_event *e;
	struct path_val *pv;
	struct inode *inode;
	struct mm_struct *mm;
	unsigned long start, end;
	u64 key = (u64)BPF_CORE_READ(bprm, file);
	u32 zero = 0, flags = 0;
	u64 len;
	long n;

	count(ST_EXEC_SEEN);
	if (!in_scope(task))
		return 0;
	count(ST_EXEC_IN);

	pv = bpf_map_lookup_elem(&exec_paths, &key);
	e = bpf_map_lookup_elem(&exec_scratch, &zero);
	if (!e) {
		bpf_map_delete_elem(&exec_paths, &key);
		return 0;
	}
	if (pv && pv->rc > 0) {
		bpf_probe_read_kernel(e->path, sizeof(e->path), pv->p);
	} else {
		e->path[0] = 0;
		flags |= EF_PATH_MISSING;
		if (pv && pv->rc == -ENAMETOOLONG)
			flags |= EF_PATH_TRUNC;
		else
			count(ST_PATH_MISS);
	}
	if (pv)
		bpf_map_delete_elem(&exec_paths, &key);

	e->h.type = REC_EXEC;
	e->h.ts = bpf_ktime_get_boot_ns();
	e->h.start_ns = BPF_CORE_READ(task, start_boottime);
	e->h.parent_start_ns = BPF_CORE_READ(task, real_parent, start_boottime);
	e->h.cgroup_id = bpf_get_current_cgroup_id();
	e->h.pid = BPF_CORE_READ(task, pid);
	e->h.tgid = BPF_CORE_READ(task, tgid);
	e->h.ppid = BPF_CORE_READ(task, real_parent, tgid);
	e->h.ns_tgid = pid_nr_inner(BPF_CORE_READ(task, group_leader, thread_pid));
	e->h.ns_sid = pid_nr_inner(BPF_CORE_READ(task, signal, pids[PIDTYPE_SID]));
	e->h.uid = (u32)bpf_get_current_uid_gid();
	e->h.loginuid = task_loginuid(task);
	e->h.mnt_ns = BPF_CORE_READ(task, nsproxy, mnt_ns, ns.inum);
	inode = BPF_CORE_READ(bprm, file, f_inode);
	e->h.dev = BPF_CORE_READ(inode, i_sb, s_dev);
	e->h.ino = BPF_CORE_READ(inode, i_ino);
	e->h.argc = BPF_CORE_READ(bprm, argc);
	e->h.pad = 0;
	if (has_tty(task))
		flags |= EF_HAS_TTY;

	n = bpf_probe_read_kernel_str(e->filename, sizeof(e->filename), BPF_CORE_READ(bprm, filename));
	if (n < 0)
		e->filename[0] = 0;
	else if (n == sizeof(e->filename))
		flags |= EF_FILENAME_TRUNC;
	n = bpf_probe_read_kernel_str(e->interp, sizeof(e->interp), BPF_CORE_READ(bprm, interp));
	if (n < 0)
		e->interp[0] = 0;
	else if (n == sizeof(e->interp))
		flags |= EF_INTERP_TRUNC;
	n = bpf_probe_read_kernel_str(e->dentry, sizeof(e->dentry), BPF_CORE_READ(bprm, file, f_path.dentry, d_name.name));
	if (n < 0)
		e->dentry[0] = 0;
	else if (n == sizeof(e->dentry))
		flags |= EF_DENTRY_TRUNC;

	mm = BPF_CORE_READ(task, mm);
	start = BPF_CORE_READ(mm, arg_start);
	end = BPF_CORE_READ(mm, arg_end);
	len = end > start ? end - start : 0;
	if (len > ARGV_MAX) {
		len = ARGV_MAX;
		flags |= EF_ARGV_TRUNC;
		count(ST_ARGV_TRUNC);
	}
	if (bpf_probe_read_user(e->argv, len, (void *)start) < 0)
		len = 0;
	e->h.argv_len = len;
	e->h.flags = flags;

	if (bpf_ringbuf_output(&exec_rb, e, sizeof(*e) - ARGV_MAX + len, 0))
		count(ST_EXEC_RING_DROPS);
	return 0;
}

SEC("tp_btf/sched_process_exit")
int BPF_PROG(on_exit, struct task_struct *task)
{
	struct exit_event *e;
	u64 id = bpf_get_current_pid_tgid();

	if ((u32)id != (u32)(id >> 32))
		return 0;
	count(ST_EXIT_SEEN);
	if (!in_scope(task))
		return 0;
	count(ST_EXIT_IN);
	e = bpf_ringbuf_reserve(&exec_rb, sizeof(*e), 0);
	if (!e) {
		count(ST_EXEC_RING_DROPS);
		return 0;
	}
	e->type = REC_EXIT;
	e->flags = 0;
	e->ts = bpf_ktime_get_boot_ns();
	e->start_ns = BPF_CORE_READ(task, start_boottime);
	e->cgroup_id = bpf_get_current_cgroup_id();
	e->pid = (u32)id;
	e->tgid = id >> 32;
	e->exit_code = BPF_CORE_READ(task, exit_code);
	e->pad = 0;
	bpf_ringbuf_submit(e, 0);
	return 0;
}

static __always_inline void fill_line_hdr(struct line_hdr *h, struct task_struct *task, u32 type)
{
	u64 id = bpf_get_current_pid_tgid();

	h->type = type;
	h->flags = has_tty(task) ? LF_HAS_TTY : 0;
	h->ts = bpf_ktime_get_boot_ns();
	h->start_ns = BPF_CORE_READ(task, group_leader, start_boottime);
	h->cgroup_id = bpf_get_current_cgroup_id();
	h->pid = (u32)id;
	h->tgid = id >> 32;
	h->len = 0;
	h->ret = 0;
}

SEC("uretprobe.multi")
int BPF_URETPROBE(on_readline, const char *ret)
{
	struct task_struct *task = (struct task_struct *)bpf_get_current_task();
	struct line_event *e;
	u32 zero = 0;
	long n;
	u64 len;

	count(ST_LINE_SEEN);
	// NULL is EOF (Ctrl-D); there is no line to send.
	if (!ret || !in_scope(task))
		return 0;
	count(ST_LINE_IN);
	e = bpf_map_lookup_elem(&line_scratch, &zero);
	if (!e)
		return 0;
	fill_line_hdr(&e->h, task, REC_LINE);
	n = bpf_probe_read_user_str(e->line, sizeof(e->line), ret);
	if (n <= 0) {
		count(ST_LINE_READ_ERRORS);
		return 0;
	}
	len = n - 1;
	if (len > LINE_MAX) {
		len = LINE_MAX;
		e->h.flags |= LF_TRUNC;
		count(ST_LINE_TRUNC);
	}
	e->h.len = len;
	if (bpf_ringbuf_output(&line_rb, e, sizeof(e->h) + len, 0))
		count(ST_LINE_RING_DROPS);
	return 0;
}

SEC("uretprobe.multi")
int BPF_URETPROBE(on_read_command, int ret)
{
	struct task_struct *task = (struct task_struct *)bpf_get_current_task();
	struct line_hdr *h;

	count(ST_BOUNDARY_SEEN);
	if (!in_scope(task))
		return 0;
	count(ST_BOUNDARY_IN);
	h = bpf_ringbuf_reserve(&line_rb, sizeof(*h), 0);
	if (!h) {
		count(ST_LINE_RING_DROPS);
		return 0;
	}
	fill_line_hdr(h, task, REC_BOUNDARY);
	h->ret = ret;
	bpf_ringbuf_submit(h, 0);
	return 0;
}
