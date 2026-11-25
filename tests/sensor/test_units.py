"""The shipped systemd units: hardening that the code depends on stays consistent (no systemd needed)."""

from pathlib import Path

UNITS = Path(__file__).resolve().parents[2] / "sensor" / "package" / "systemd"


def directives(name: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for line in (UNITS / name).read_text().splitlines():
        if line and not line.startswith(("#", "[")):
            key, _, value = line.partition("=")
            found.setdefault(key, []).append(value)
    return found


def test_capture_sees_only_its_own_proc_entries_and_gets_the_boot_id_from_systemd() -> None:
    unit = directives("rogue-capture.service")
    assert unit["ProtectProc"] == ["invisible"]
    assert unit["ProcSubset"] == ["pid"]
    # ProcSubset=pid hides /proc/sys/kernel/random/boot_id; without --boot-id capture refuses to start
    [exec_start] = unit["ExecStart"]
    assert exec_start.split()[-2:] == ["--boot-id", "%b"]


def test_capture_keeps_only_the_bpf_capabilities() -> None:
    unit = directives("rogue-capture.service")
    assert unit["CapabilityBoundingSet"] == ["CAP_BPF CAP_PERFMON"]
    assert unit["AmbientCapabilities"] == ["CAP_BPF CAP_PERFMON"]
    assert unit["NoNewPrivileges"] == ["yes"]
