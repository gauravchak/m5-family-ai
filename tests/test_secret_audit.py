from scripts.secret_audit import scan_repo


def test_repo_contains_no_secrets_or_personal_data() -> None:
    hits = scan_repo()
    assert hits == [], f"Found disallowed secrets/personal references: {hits}"
