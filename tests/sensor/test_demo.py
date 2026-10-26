import pandas as pd

from rogue_sensor.demo import MAX_COMMANDS, MIN_COMMANDS, pick


def view() -> pd.DataFrame:
    rows = []
    for label, source, count, length in [(0, "h1", 4, 8), (0, "h2", 3, 3), (1, "a1", 4, 50), (1, "a2", 4, 7)]:
        for session in range(count):
            for step in range(length):
                rows.append(
                    {
                        "id": f"{source}/s{session}/{step}",
                        "text": f"cmd {step}",
                        "label": label,
                        "group": f"{source}:{session}",
                        "split": "test" if session else "train",
                        "source": source,
                        "trajectory_id": f"s{session}",
                    }
                )
    return pd.DataFrame(rows)


def test_only_long_enough_held_out_sessions_are_picked_and_capped() -> None:
    chosen = pick(view(), humans=3, ais=4, seed=1)
    assert sorted(label for _, label, _ in chosen) == [0, 0, 0, 1, 1, 1, 1]
    assert all(MIN_COMMANDS <= len(commands) <= MAX_COMMANDS for _, _, commands in chosen)
    assert {source for source, _, _ in chosen} == {"h1", "a1", "a2"}  # h2 sessions are too short; train rows never


def test_the_choice_is_seeded_and_spread_over_sources() -> None:
    assert pick(view(), 2, 2, seed=5) == pick(view(), 2, 2, seed=5)
    assert {s for s, label, _ in pick(view(), 0, 2, seed=5) if label} == {"a1", "a2"}
