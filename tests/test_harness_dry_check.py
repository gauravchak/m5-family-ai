from harness_lab.runner import dry_check_tasks, load_all_tasks


def test_public_and_research_tasks_dry_check() -> None:
    tasks = load_all_tasks()
    assert len(tasks) >= 12
    assert dry_check_tasks(tasks) == 0
