// SPDX-License-Identifier: GPL-2.0
// M0 feasibility spike: exec, exit and bash readline capture, scoped in-kernel to one cgroup v2 subtree.
//go:build ignore

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>

char LICENSE[] SEC("license") = "GPL";

#define ARGV_MAX 16384
#define LINE_MAX 16384
#define PATH_LEN 256
#define NAME_LEN 64
#define FMODE_EXEC_BIT 0x20

enum ev_type { EV_EXEC = 1, EV_EXIT = 2, EV_LINE = 3, EV_BOUNDARY = 4 };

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
	ST_RB_DROP,
	ST_PATH_MISS,
	ST_ARGV_TRUNC,
	ST_MAX,
};

struct exec_event {
	u32 type;
	u32 pid;
	u32 tgid;
	u32 ppid;
	u32 ns_tgid;
	u32 sid;
	u32 uid;
	u32 loginuid;
	u32 has_tty;
	u32 mnt_ns;
	u32 dev;
	u32 path_found;
	u64 ino;
	u64 cgroup_id;
	u64 ts;
	u32 argc;
	u32 argv_len;
	u32 argv_trunc;
	u32 pad;
	char comm[16];
	char dentry[NAME_LEN];
	char filename[PATH_LEN];
	char interp[PATH_LEN];
	char path[PATH_LEN];
	char argv[ARGV_MAX];
};

struct exit_event {
	u32 type;
	u32 pid;
	u32 tgid;
	u32 exit_code;
	u64 cgroup_id;
	u64 ts;
};

struct line_event {
	u32 type;
	u32 pid;
	u32 tgid;
	u32 has_tty;
	u32 len;
	u32 trunc;
	u64 cgroup_id;
	u64 ts;
	char comm[16];
	char line[LINE_MAX];
};

struct boundary_event {
	u32 type;
	u32 pid;
	u32 tgid;
	s32 ret;
	u64 cgroup_id;
	u64 ts;
};

struct path_buf {
	char p[PATH_LEN];
};

const struct exec_event *unused_exec __attribute__((unused));
const struct exit_event *unused_exit __attribute__((unused));
const struct line_event *unused_line __attribute__((unused));
const struct boundary_event *unused_boundary __attribute__((unused));

volatile const u32 self_tgid = 0;

struct {
	__uint(type, BPF_MAP_TYPE_CGROUP_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, u32);
} scope SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 8 << 20);
} events SEC(".maps");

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
	__type(value, struct path_buf);
} exec_paths SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, u32);
	__type(value, struct path_buf);
} path_scratch SEC(".maps");

static __always_inline void count(u32 idx)
{
	u64 *v = bpf_map_lookup_elem(&stats, &idx);
	if (v)
		(*v)++;
}

// Scope check: the current task is in the scope cgroup or below it, and is not the spike itself.
static __always_inline bool in_scope(void)
{
	if ((u32)(bpf_get_current_pid_tgid() >> 32) == self_tgid)
		return false;
	return bpf_current_task_under_cgroup(&scope, 0) == 1;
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

SEC("fentry/security_file_open")
int BPF_PROG(on_file_open, struct file *file)
{
	struct path_buf *buf;
	u32 zero = 0;
	u64 key = (u64)file;

	// do_open_execat opens with __FMODE_EXEC in the open flags; 6.17's OPEN_FMODE no longer copies it into f_mode.
	if (!(BPF_CORE_READ(file, f_flags) & FMODE_EXEC_BIT))
		return 0;
	count(ST_OPEN_EXEC_SEEN);
	if (!in_scope())
		return 0;
	count(ST_OPEN_EXEC_IN);
	buf = bpf_map_lookup_elem(&path_scratch, &zero);
	if (!buf)
		return 0;
	if (bpf_d_path(&file->f_path, buf->p, sizeof(buf->p)) < 0)
		return 0;
	// Keyed by struct file: the ELF interpreter (ld.so) and a script's interpreter are exec-opened too.
	bpf_map_update_elem(&exec_paths, &key, buf, BPF_ANY);
	return 0;
}

SEC("tp_btf/sched_process_exec")
int BPF_PROG(on_exec, struct task_struct *task, pid_t old_pid, struct linux_binprm *bprm)
{
	struct exec_event *e;
	struct path_buf *pb;
	struct inode *inode;
	struct mm_struct *mm;
	unsigned long start, end;
	u64 len;
	u64 key = (u64)BPF_CORE_READ(bprm, file);

	count(ST_EXEC_SEEN);
	if (!in_scope())
		return 0;
	count(ST_EXEC_IN);

	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count(ST_RB_DROP);
		bpf_map_delete_elem(&exec_paths, &key);
		return 0;
	}
	e->type = EV_EXEC;
	e->pid = BPF_CORE_READ(task, pid);
	e->tgid = BPF_CORE_READ(task, tgid);
	e->ppid = BPF_CORE_READ(task, real_parent, tgid);
	e->ns_tgid = pid_nr_inner(BPF_CORE_READ(task, group_leader, thread_pid));
	e->sid = pid_nr_inner(BPF_CORE_READ(task, signal, pids[PIDTYPE_SID]));
	e->uid = (u32)bpf_get_current_uid_gid();
	e->loginuid = BPF_CORE_READ(task, loginuid.val);
	e->has_tty = BPF_CORE_READ(task, signal, tty) != NULL;
	e->mnt_ns = BPF_CORE_READ(task, nsproxy, mnt_ns, ns.inum);
	inode = BPF_CORE_READ(bprm, file, f_inode);
	e->dev = BPF_CORE_READ(inode, i_sb, s_dev);
	e->ino = BPF_CORE_READ(inode, i_ino);
	e->cgroup_id = bpf_get_current_cgroup_id();
	e->ts = bpf_ktime_get_boot_ns();
	e->argc = BPF_CORE_READ(bprm, argc);
	e->pad = 0;
	bpf_get_current_comm(e->comm, sizeof(e->comm));
	bpf_probe_read_kernel_str(e->dentry, sizeof(e->dentry), BPF_CORE_READ(bprm, file, f_path.dentry, d_name.name));
	bpf_probe_read_kernel_str(e->filename, sizeof(e->filename), BPF_CORE_READ(bprm, filename));
	bpf_probe_read_kernel_str(e->interp, sizeof(e->interp), BPF_CORE_READ(bprm, interp));

	pb = bpf_map_lookup_elem(&exec_paths, &key);
	if (pb) {
		bpf_probe_read_kernel(e->path, sizeof(e->path), pb->p);
		e->path_found = 1;
		bpf_map_delete_elem(&exec_paths, &key);
	} else {
		e->path[0] = 0;
		e->path_found = 0;
		count(ST_PATH_MISS);
	}

	mm = BPF_CORE_READ(task, mm);
	start = BPF_CORE_READ(mm, arg_start);
	end = BPF_CORE_READ(mm, arg_end);
	len = end > start ? end - start : 0;
	e->argv_trunc = 0;
	if (len > ARGV_MAX) {
		len = ARGV_MAX;
		e->argv_trunc = 1;
		count(ST_ARGV_TRUNC);
	}
	if (bpf_probe_read_user(e->argv, len, (void *)start) < 0)
		len = 0;
	e->argv_len = len;

	bpf_ringbuf_submit(e, 0);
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
	if (!in_scope())
		return 0;
	count(ST_EXIT_IN);
	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count(ST_RB_DROP);
		return 0;
	}
	e->type = EV_EXIT;
	e->pid = (u32)id;
	e->tgid = id >> 32;
	e->exit_code = BPF_CORE_READ(task, exit_code);
	e->cgroup_id = bpf_get_current_cgroup_id();
	e->ts = bpf_ktime_get_boot_ns();
	bpf_ringbuf_submit(e, 0);
	return 0;
}

static __always_inline int emit_line(const char *ret)
{
	struct line_event *e;
	struct task_struct *task;
	u64 id;
	long n;

	count(ST_LINE_SEEN);
	if (!in_scope() || !ret)
		return 0;
	count(ST_LINE_IN);
	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count(ST_RB_DROP);
		return 0;
	}
	id = bpf_get_current_pid_tgid();
	task = (struct task_struct *)bpf_get_current_task();
	e->type = EV_LINE;
	e->pid = (u32)id;
	e->tgid = id >> 32;
	e->has_tty = BPF_CORE_READ(task, signal, tty) != NULL;
	e->cgroup_id = bpf_get_current_cgroup_id();
	e->ts = bpf_ktime_get_boot_ns();
	bpf_get_current_comm(e->comm, sizeof(e->comm));
	n = bpf_probe_read_user_str(e->line, sizeof(e->line), ret);
	e->len = n > 0 ? n - 1 : 0;
	e->trunc = n == sizeof(e->line);
	bpf_ringbuf_submit(e, 0);
	return 0;
}

static __always_inline int emit_boundary(int ret)
{
	struct boundary_event *e;
	u64 id;

	count(ST_BOUNDARY_SEEN);
	if (!in_scope())
		return 0;
	count(ST_BOUNDARY_IN);
	e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
	if (!e) {
		count(ST_RB_DROP);
		return 0;
	}
	id = bpf_get_current_pid_tgid();
	e->type = EV_BOUNDARY;
	e->pid = (u32)id;
	e->tgid = id >> 32;
	e->ret = ret;
	e->cgroup_id = bpf_get_current_cgroup_id();
	e->ts = bpf_ktime_get_boot_ns();
	bpf_ringbuf_submit(e, 0);
	return 0;
}

SEC("uretprobe")
int BPF_URETPROBE(on_readline, const char *ret)
{
	return emit_line(ret);
}

SEC("uretprobe.multi")
int BPF_URETPROBE(on_readline_multi, const char *ret)
{
	return emit_line(ret);
}

SEC("uretprobe")
int BPF_URETPROBE(on_read_command, int ret)
{
	return emit_boundary(ret);
}

SEC("uretprobe.multi")
int BPF_URETPROBE(on_read_command_multi, int ret)
{
	return emit_boundary(ret);
}
