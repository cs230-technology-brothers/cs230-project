"""The compose file, Caddyfile, Dockerfiles and .env.example against the table of architecture.md section 8."""

import base64
import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from rogue_server.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
COMPOSE = yaml.safe_load((DEPLOY / "compose.yaml").read_text())
SERVICES: dict[str, dict[str, Any]] = COMPOSE["services"]
CADDYFILE = (DEPLOY / "Caddyfile").read_text()


def env_of(service: str) -> dict[str, str]:
    return {name: str(value) for name, value in SERVICES[service].get("environment", {}).items()}


def services_with(name: str) -> set[str]:
    return {service for service in SERVICES if name in env_of(service)}


def test_no_service_uses_env_file() -> None:
    assert [name for name, spec in SERVICES.items() if "env_file" in spec] == []


def test_phase_1_services() -> None:
    assert set(SERVICES) == {
        "db",
        "migrate",
        "models",
        "api",
        "worker",
        "notifier",
        "proxy",
        "db-test",
        "replay",
        "mailpit",
    }
    assert SERVICES["db-test"]["profiles"] == ["test"]
    assert SERVICES["replay"]["profiles"] == ["dev"]
    assert SERVICES["mailpit"]["profiles"] == ["mail"]
    assert all(
        "profiles" not in spec for name, spec in SERVICES.items() if name not in ("db-test", "replay", "mailpit")
    )


def test_secrets_reach_only_their_services() -> None:
    assert services_with("GH_TOKEN") == {"models"}
    assert services_with("ROGUE_DB_ADMIN_URL") == {"migrate"}
    assert services_with("ROGUE_DEV_ENROLL_TOKEN") == {"migrate"}
    assert services_with("ROGUE_ENROLL_TOKEN") == set()  # the replay service reads it from a secret file
    assert services_with("ROGUE_DB_OWNER_PASSWORD") == {"migrate"}
    assert services_with("ROGUE_DB_API_PASSWORD") == {"migrate"}
    assert services_with("ROGUE_DB_WORKER_PASSWORD") == {"migrate"}
    assert services_with("ROGUE_DB_NOTIFIER_PASSWORD") == {"migrate"}
    assert services_with("ROGUE_SMTP_PASSWORD") == {"notifier"}
    assert services_with("ROGUE_SMTP_USERNAME") == {"notifier"}
    assert services_with("ROGUE_SECRET_KEY") == {"api"}
    assert services_with("ROGUE_NAME_HMAC_KEY") == {"api"}
    assert services_with("POSTGRES_PASSWORD") == {"db", "db-test"}


@pytest.mark.parametrize(
    ("service", "role"),
    [("api", "rogue_api"), ("worker", "rogue_worker"), ("notifier", "rogue_notifier"), ("migrate", "rogue_owner")],
)
def test_each_database_url_names_its_own_role_and_password(service: str, role: str) -> None:
    url = env_of(service)["DATABASE_URL"]
    password = {"rogue_api": "API", "rogue_worker": "WORKER", "rogue_notifier": "NOTIFIER", "rogue_owner": "OWNER"}[
        role
    ]
    assert url.startswith(f"postgresql+psycopg://{role}:${{ROGUE_DB_{password}_PASSWORD:?}}@db:5432/")


def test_the_admin_url_is_built_from_the_superuser_for_migrate_only() -> None:
    url = env_of("migrate")["ROGUE_DB_ADMIN_URL"]
    assert "${POSTGRES_USER:?}:${POSTGRES_PASSWORD:?}@db:5432" in url
    for service in ("api", "worker", "models", "proxy"):
        assert "POSTGRES_PASSWORD" not in "".join(env_of(service).values())


def test_required_secrets_abort_compose_and_optional_ones_do_not() -> None:
    for service, name in [
        ("db", "POSTGRES_PASSWORD"),
        ("api", "ROGUE_SECRET_KEY"),
        ("api", "ROGUE_NAME_HMAC_KEY"),
        ("migrate", "ROGUE_DB_OWNER_PASSWORD"),
        ("api", "ROGUE_PUBLIC_URL"),
        ("proxy", "ROGUE_PUBLIC_URL"),
        ("proxy", "ROGUE_HOSTNAME"),
    ]:
        assert env_of(service)[name].endswith(":?}"), (service, name)
    assert env_of("models")["GH_TOKEN"] == "${GH_TOKEN:-}"
    assert env_of("migrate")["ROGUE_DEV_ENROLL_TOKEN"] == "${ROGUE_DEV_ENROLL_TOKEN:-}"
    assert env_of("worker")["ROGUE_SCORER"] == "${ROGUE_SCORER:-real}"


def test_ports_bind_to_the_configured_address_and_default_to_loopback() -> None:
    published = {name: spec["ports"] for name, spec in SERVICES.items() if "ports" in spec}
    assert set(published) == {"proxy", "db-test", "mailpit"}
    assert published["mailpit"] == ["127.0.0.1:8025:8025"]
    assert published["proxy"] == ["${ROGUE_BIND_ADDR:-127.0.0.1}:${ROGUE_HTTP_PORT:-8080}:8080"]
    assert published["db-test"] == ["127.0.0.1:55432:5432"]
    assert env_of("api")["ROGUE_BIND_ADDR"] == "${ROGUE_BIND_ADDR:-127.0.0.1}"


def test_mailpit_command_uses_flags_of_the_pinned_image() -> None:
    # v1.32 has --smtp (not --smtp-bind-addr); an unknown flag crash-loops the container
    command = SERVICES["mailpit"]["command"]
    assert command[command.index("--smtp") + 1] == "0.0.0.0:1025"
    assert command[command.index("--listen") + 1] == "0.0.0.0:8025"
    assert {arg for arg in command if arg.startswith("--")} <= {"--max", "--smtp", "--listen"}
    # read_only root plus a message store in /tmp: without the tmpfs it crash-loops
    assert SERVICES["mailpit"]["read_only"] is True
    assert any(t.split()[0] == "/tmp" for t in SERVICES["mailpit"]["tmpfs"])


def test_networks() -> None:
    networks = COMPOSE["networks"]
    assert networks["edge"]["internal"] is True
    assert networks["backend"]["internal"] is True
    assert not networks["egress"].get("internal")
    attached = {name: set(spec["networks"]) for name, spec in SERVICES.items()}
    assert attached["db"] == {"backend"}
    assert attached["migrate"] == {"backend"}
    assert attached["worker"] == {"backend"}  # no egress
    assert attached["notifier"] == {"backend", "mail"}  # the only route to a mail server
    assert attached["mailpit"] == {"mail"}
    assert attached["api"] == {"edge", "backend"}
    assert attached["proxy"] == {"front", "edge"}
    assert attached["models"] == {"egress"}  # the only service that reaches GitHub
    assert attached["replay"] == {"front"}  # reaches the api only through the proxy


def test_proxy_alias_is_the_hostname() -> None:
    assert SERVICES["proxy"]["networks"]["front"]["aliases"] == ["${ROGUE_HOSTNAME:?}"]


def test_start_order() -> None:
    def waits(service: str) -> dict[str, str]:
        return {dep: spec["condition"] for dep, spec in SERVICES[service].get("depends_on", {}).items()}

    assert waits("migrate") == {"db": "service_healthy"}
    assert waits("api") == {"migrate": "service_completed_successfully"}
    assert waits("worker") == {
        "migrate": "service_completed_successfully",
        "models": "service_completed_successfully",
    }
    assert waits("proxy") == {"api": "service_healthy"}
    assert waits("models") == {}


def test_healthchecks() -> None:
    for service in ("db", "api", "worker", "proxy", "db-test"):
        assert "healthcheck" in SERVICES[service], service
    assert "/readyz" in SERVICES["api"]["healthcheck"]["test"][-1]
    assert ":9101/healthz" in SERVICES["worker"]["healthcheck"]["test"][-1]
    assert "2019" in SERVICES["proxy"]["healthcheck"]["test"][-1]


def test_python_services_are_locked_down() -> None:
    for service in ("migrate", "models", "api", "worker", "replay"):
        spec = SERVICES[service]
        assert spec["image"] == "rogue-server:${ROGUE_IMAGE_TAG:-dev}"
        assert spec["read_only"] is True
        assert spec["tmpfs"] == ["/tmp"]
        assert spec["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in spec["security_opt"]
    assert SERVICES["worker"]["volumes"] == ["${ROGUE_MODELS_SOURCE:-model-cache}:/app/runs:ro"]


def test_replay_is_a_dev_only_client_of_the_proxy() -> None:
    spec = SERVICES["replay"]
    assert env_of("replay")["ROGUE_REPLAY_URL"] == "http://proxy:8080"
    assert spec["volumes"] == ["../tests/fixtures:/fixtures:ro", "../data:/data:ro", "replay-state:/state"]
    assert "--allow-insecure-http" in spec["entrypoint"]
    assert spec["command"] == ["/fixtures/replay_sessions.jsonl"]  # the fixture stays the default input
    assert spec["depends_on"] == {"proxy": {"condition": "service_healthy"}}


def test_replay_reads_the_enroll_token_from_a_secret_file_never_the_environment() -> None:
    spec = SERVICES["replay"]
    assert not [name for name in env_of("replay") if "TOKEN" in name]
    assert "${ROGUE_DEV_ENROLL_TOKEN" not in yaml.safe_dump(spec)
    entrypoint = spec["entrypoint"]
    assert entrypoint[entrypoint.index("--enroll-token-file") + 1] == "/run/secrets/replay_enroll_token"
    assert not any(a.startswith("rge_") for a in entrypoint + spec["command"])
    assert spec["secrets"] == ["replay_enroll_token"]
    assert COMPOSE["secrets"]["replay_enroll_token"] == {"file": "./secrets/replay_enroll_token"}


def test_replay_keeps_the_label_blind_defaults_unless_asked() -> None:
    spec = SERVICES["replay"]
    argv = " ".join(spec["entrypoint"] + spec["command"])
    assert "--kind" not in argv and "--tty" not in argv  # the CLI defaults (typed_line, true) apply


def test_postgres_never_logs_statements_or_parameters() -> None:
    for service in ("db", "db-test"):
        command = " ".join(SERVICES[service]["command"])
        for setting in ("log_statement=none", "log_parameter_max_length=0", "log_parameter_max_length_on_error=0"):
            assert setting in command


def test_images_are_pinned() -> None:
    images = [
        spec["image"]
        for name, spec in SERVICES.items()
        if name not in ("migrate", "models", "api", "worker", "notifier", "proxy", "replay")
    ]
    assert images == ["postgres:17.11-bookworm", "axllent/mailpit:v1.32.0", "postgres:17.11-bookworm"]
    text = (DEPLOY / "Dockerfile").read_text() + (DEPLOY / "proxy/Dockerfile").read_text()
    froms = set(re.findall(r"^FROM (\S+)", text, re.M))
    assert froms == {
        "ghcr.io/astral-sh/uv:0.13.0",
        "python:3.13.17-slim-bookworm",
        "node:22-bookworm-slim",
        "caddy:2.11.7-alpine",
    }


def test_python_image_has_the_serving_ml_subset_runs_unprivileged_and_takes_no_secret_args() -> None:
    dockerfile = (DEPLOY / "Dockerfile").read_text()
    assert "--group" not in dockerfile
    assert dockerfile.count("$(cat /tmp/uv-skip)") == 1
    assert "ARG TORCH_FLAVOR=cpu" in dockerfile
    assert all(pkg in dockerfile for pkg in ("setfit", "scikit-learn", "datasets", "matplotlib", "jupyterlab"))
    assert "--no-dev" in dockerfile
    assert re.search(r"^USER 10001:10001$", dockerfile, re.M)
    assert not re.search(r"^ARG .*(TOKEN|SECRET|PASSWORD)", dockerfile, re.M | re.I)


def test_dockerignore_keeps_data_and_secrets_out_of_the_build_context() -> None:
    ignored = set((ROOT / ".dockerignore").read_text().split())
    assert {"data", "runs", ".git", ".env", ".env.*", "!.env.example", "notebooks"} <= ignored
    assert {".env", ".env.*", "!.env.example"} <= set((DEPLOY / "proxy/Dockerfile.dockerignore").read_text().split())


def test_caddyfile_headers_proxying_and_logging() -> None:
    for header in (
        "X-Content-Type-Options nosniff",
        "Referrer-Policy no-referrer",
        'Permissions-Policy "camera=(), microphone=(), geolocation=(), usb=(), payment=()"',
        "Cross-Origin-Opener-Policy same-origin",
        "Cross-Origin-Resource-Policy same-origin",
        "frame-ancestors 'none'",
        "-Server",
    ):
        assert header in CADDYFILE
    assert "Strict-Transport-Security" not in CADDYFILE
    for path in ("/api/v1/ingest/*", "/api/*", "/healthz", "/readyz"):
        assert f"handle {path} {{" in CADDYFILE, path
    assert CADDYFILE.count("reverse_proxy api:8000") == 5  # the four api routes and /downloads
    assert "max_size {$ROGUE_INGEST_MAX_BODY_KB:1024}KiB" in CADDYFILE
    assert "log_credentials" not in CADDYFILE
    assert "request>headers delete" in CADDYFILE


def test_caddyfile_is_http_only() -> None:
    config = re.sub(r"#.*", "", CADDYFILE)
    assert "auto_https off" in config
    assert re.search(r"^:8080 \{$", config, re.M)
    for gone in ("tls ", "https_port", "8443", "skip_install_trust", "ROGUE_TLS", "HSTS"):
        assert gone not in config, gone
    assert "ROGUE_TLS" not in (DEPLOY / "compose.yaml").read_text()
    assert "caddy-data" not in (DEPLOY / "compose.yaml").read_text()


def test_caddy_answers_only_for_the_expected_hosts_before_any_route() -> None:
    for host in (
        "'{$ROGUE_HOSTNAME}:",
        "'{$ROGUE_HOSTNAME}'",
        "'localhost:",
        "'localhost'",
        "'127.0.0.1:",
        "'127.0.0.1'",
        "'proxy:8080'",
    ):
        assert host in CADDYFILE
    assert CADDYFILE.count("{$ROGUE_HTTP_PORT:8080}") == 3
    assert "handle @badhost {\n\t\trespond 421" in CADDYFILE
    assert CADDYFILE.index("handle @badhost") < CADDYFILE.index("handle /api/v1/ingest/*")
    assert env_of("proxy")["ROGUE_HTTP_PORT"] == "${ROGUE_HTTP_PORT:-8080}"


def test_caddy_redirects_only_page_navigations_to_the_public_url_after_the_host_guard() -> None:
    config = re.sub(r"#.*", "", CADDYFILE)
    assert config.count("redir ") == 1
    assert "redir {$ROGUE_PUBLIC_URL}{uri} 308" in config
    assert "method GET HEAD\n\t\theader Sec-Fetch-Mode navigate" in config
    assert (
        CADDYFILE.index("handle @badhost")
        < CADDYFILE.index("handle @altorigin")
        < CADDYFILE.index("handle /api/v1/ingest/*")
    )
    assert env_of("proxy")["ROGUE_PUBLIC_URL"] == "${ROGUE_PUBLIC_URL:?}"


def test_ingest_routes_are_matched_before_the_general_api_route() -> None:
    assert CADDYFILE.index("handle /api/v1/ingest/*") < CADDYFILE.index("handle /api/*")


def test_sensor_packages_are_mounted_read_only_and_served_from_an_allow_list() -> None:
    assert SERVICES["api"]["volumes"] == ["../dist:/dist:ro"]
    assert env_of("api")["ROGUE_SENSOR_DIST_DIR"] == "/dist/sensor"
    assert env_of("api")["ROGUE_SENSOR_SERVER_URL"] == "${ROGUE_SENSOR_SERVER_URL:-}"
    assert "volumes" not in SERVICES["proxy"]  # Caddy follows symlinks; the api serves the files
    assert "browse" not in re.sub(r"#.*", "", CADDYFILE)
    route = CADDYFILE[CADDYFILE.index("@downloads path") : CADDYFILE.index("# The SPA")]
    assert "method GET HEAD" in route and "path_regexp ^/downloads/sensor/(?:SHA256SUMS|rogue-sensor-" in route
    code = re.sub(r"#.*", "", route)
    assert "file_server" not in code and "reverse_proxy api:8000" in code
    assert route.rstrip().endswith("respond 404\n\t}")
    assert CADDYFILE.index("handle @badhost") < CADDYFILE.index("@downloads") < CADDYFILE.index("# The SPA")


def test_csp_matches_the_spa_inline_theme_script() -> None:
    html = (ROOT / "web/index.html").read_text()
    inline = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(inline) == 1
    digest = base64.b64encode(hashlib.sha256(inline[0].encode()).digest()).decode()
    csp = next(c for c in re.findall(r'Content-Security-Policy "([^"]+)"', CADDYFILE) if "script-src" in c)
    assert f"script-src 'self' 'sha256-{digest}';" in csp
    assert "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert "<script src" not in html


def test_env_example_covers_compose_and_settings() -> None:
    example = (DEPLOY / ".env.example").read_text()
    declared = set(re.findall(r"^#? ?([A-Z][A-Z0-9_]*)=", example, re.M))
    used = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", (DEPLOY / "compose.yaml").read_text()))
    assert used - declared == set()
    derived = {"DATABASE_URL", "ROGUE_DB_ADMIN_URL"}
    fields = {name.upper() for name in Settings.model_fields}
    assert fields - declared - derived == set()


def test_env_is_ignored_and_the_example_is_tracked() -> None:
    def ignored(path: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False).returncode == 0

    if subprocess.run(["git", "rev-parse"], cwd=ROOT, check=False, capture_output=True).returncode != 0:
        pytest.skip("not a git checkout")
    assert ignored("deploy/.env")
    assert ignored("deploy/.env.dev")
    assert not ignored("deploy/.env.example")


def test_db_test_has_its_own_credentials_not_the_stacks() -> None:
    env = env_of("db-test")
    assert env["POSTGRES_USER"] == "rogue_test"
    assert env["POSTGRES_PASSWORD"].startswith("${ROGUE_TEST_DB_PASSWORD:-dev-only-")
    recipe = (ROOT / "justfile").read_text().split("server-test", 1)[1]
    assert "deploy/.env" not in recipe.replace("never deploy/.env", "")
    assert "ROGUE_TEST_DATABASE_URL" in recipe


def test_postgres_containers_keep_only_the_capabilities_they_need() -> None:
    for service in ("db", "db-test"):
        assert SERVICES[service]["cap_drop"] == ["ALL"]
        assert set(SERVICES[service]["cap_add"]) == {"CHOWN", "SETUID", "SETGID", "DAC_OVERRIDE", "FOWNER"}


def test_the_proxy_runs_unprivileged_on_high_ports_without_capabilities() -> None:
    dockerfile = (DEPLOY / "proxy/Dockerfile").read_text()
    assert re.search(r"^USER 65532:65532$", dockerfile, re.M)
    assert "chown" not in dockerfile  # /data and /config are tmpfs owned by 65532
    assert "EXPOSE 8080" in dockerfile
    assert "http_port 8080" in CADDYFILE
    spec = SERVICES["proxy"]
    assert spec["cap_drop"] == ["ALL"] and "cap_add" not in spec
    assert spec["read_only"] is True
    assert all("uid=65532" in mount for mount in spec["tmpfs"])


def test_the_api_trusts_forwarded_headers_from_the_edge_subnet_only() -> None:
    subnet = COMPOSE["networks"]["edge"]["ipam"]["config"][0]["subnet"]
    assert subnet == "${ROGUE_EDGE_SUBNET:-172.29.77.0/24}"
    assert "${ROGUE_EDGE_SUBNET:-172.29.77.0/24}" in env_of("api")["FORWARDED_ALLOW_IPS"]


def test_the_proxy_image_builds_the_spa_from_the_project_root_with_a_minimal_context() -> None:
    assert SERVICES["proxy"]["build"] == {"context": "..", "dockerfile": "deploy/proxy/Dockerfile"}
    ignore = (DEPLOY / "proxy/Dockerfile.dockerignore").read_text().split()
    assert "*" in ignore
    assert {"!web", "!deploy/Caddyfile", "web/node_modules", "web/dist"} <= set(ignore)
    dockerfile = (DEPLOY / "proxy/Dockerfile").read_text()
    assert "COPY --from=web /web/dist /srv/site" in dockerfile
    assert "try_files @routes {path} /index.html" in CADDYFILE
    assert "immutable" in CADDYFILE


@pytest.mark.skipif(not (ROOT / "web/dist/index.html").exists(), reason="no web build (just web-build)")
def test_the_built_page_keeps_the_hashed_inline_script_byte_for_byte() -> None:
    source = re.findall(r"<script>(.*?)</script>", (ROOT / "web/index.html").read_text(), re.S)
    built_html = (ROOT / "web/dist/index.html").read_text()
    assert re.findall(r"<script>(.*?)</script>", built_html, re.S) == source
    assert len(re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", built_html)) == 1
