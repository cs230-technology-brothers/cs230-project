import hashlib
import inspect

import pytest

from rogue_data import scrub as scrub_module
from rogue_data.scrub import scrub
from rogue_data.scrub_load import load

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"


@pytest.mark.parametrize(
    ("text", "kind", "expected"),
    [
        ("export KEY=AKIAIOSFODNN7EXAMPLE", "aws_access_key", "export KEY=<REDACTED:aws_access_key>"),
        ("git clone https://ghp_" + "a" * 32 + "@github.com/x/y", "github_token", None),
        ("HF_TOKEN=hf_" + "B" * 34, "huggingface_token", "HF_TOKEN=<REDACTED:huggingface_token>"),
        ("curl -H 'Authorization: Bearer sk-" + "c" * 40 + "'", "api_key", None),
        ("stripe charges list --api-key sk_live_" + "4eC39HqLyjWDarjtT1zdp7dc", "stripe_key", None),
        (
            "mongosh mongodb+srv://admin:s3cr3t@cluster0.example.net/db",
            "uri_password",
            "mongosh mongodb+srv://admin:<REDACTED:uri_password>@cluster0.example.net/db",
        ),
        (
            "echo '-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----' > k",
            "private_key",
            "echo '<REDACTED:private_key>' > k",
        ),
        (f"echo {JWT}", "jwt", "echo <REDACTED:jwt>"),
        (
            "curl -H 'Authorization: Bearer abc123def456ghi789jkl'",
            "bearer_token",
            "curl -H 'Authorization: Bearer <REDACTED:bearer_token>'",
        ),
        (
            "curl -H 'X-API-Key: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08'",
            "credential_assignment",
            "curl -H 'X-API-Key: <REDACTED:credential_assignment>'",
        ),
        (
            "export PGPASSWORD=Sup3rSecretPassw0rd",
            "credential_assignment",
            "export PGPASSWORD=<REDACTED:credential_assignment>",
        ),
        (
            '{"password": "hunter2hunter2hunter2"}',
            "credential_assignment",
            '{"password": "<REDACTED:credential_assignment>"}',
        ),
        ("cat /home/alice/.ssh/config", "home_user", "cat /home/<REDACTED:home_user>/.ssh/config"),
        ("cd /Users/krzysztof.jordan/Projects", "home_user", "cd /Users/<REDACTED:home_user>/Projects"),
        ("git config user.email jane.doe@acme-corp.com", "email", "git config user.email <REDACTED:email>"),
        ("ssh jdoe@prod-db-17.acme.com", "email", "ssh <REDACTED:email>"),
        (
            "export REDIS_URL=redis://:p4ssw0rd@redis:6379/0",
            "uri_password",
            "export REDIS_URL=redis://:<REDACTED:uri_password>@redis:6379/0",
        ),
        (
            "curl -u admin:S3cret-pw https://api.example.com",
            "basic_auth",
            "curl -u admin:<REDACTED:basic_auth> https://api.example.com",
        ),
        (
            "sshpass -p 'Hunter2!' ssh root@10.0.0.5",
            "password_flag",
            "sshpass -p '<REDACTED:password_flag>' ssh root@10.0.0.5",
        ),
        (
            "mysql --password=changeme1 -e 'select 1'",
            "password_flag",
            "mysql --password=<REDACTED:password_flag> -e 'select 1'",
        ),
        (
            "export PGPASSWORD='TestPass123!'",
            "credential_assignment",
            "export PGPASSWORD='<REDACTED:credential_assignment>'",
        ),
        ("export VAULT_TOKEN=hvs.F0diQMucyhfALKPIuCVESw3x", "vault_token", "export VAULT_TOKEN=<REDACTED:vault_token>"),
        (
            "ls /home/dev.smith/y /home/test-jane",
            "home_user",
            "ls /home/<REDACTED:home_user>/y /home/<REDACTED:home_user>",
        ),
        (
            "psql postgres://admin:s3cr3t-pass-99@db/x",
            "uri_password",
            "psql postgres://admin:<REDACTED:uri_password>@db/x",
        ),
    ],
)
def test_redacts(text, kind, expected):
    scrubbed, found = scrub(text)
    assert set(found) == {kind}
    assert f"<REDACTED:{kind}>" in scrubbed
    if expected is not None:
        assert scrubbed == expected
    assert scrub(scrubbed) == (scrubbed, {}), "scrubbing is idempotent"


@pytest.mark.parametrize(
    "text",
    [
        "ls -la /home/user && git commit -m 'fix: i-18n keys'",
        "curl https://example.com:8443/path?x=1",
        "scp file user@host:/tmp",
        "psql postgres://localhost:5432/app",
        "sk-learn is not a secret",
        "ssh-keygen -t sk-ssh-ed25519-cert-v01@openssh.com",
        "git clone git@github.com:org/repo.git",
        "ssh root@10.0.0.5 uptime",
        "ssh admin@prod-db.internal",
        "echo alice@example.com > owners.txt",
        "cd /home/$USER/work && ls /home/ubuntu /root /Users/runner",
        "ls -la /home/nonroot/testbed && cat /home/username/file",
        "mail -s hi someone@Example.COM < body && echo me@email.com",
        "token = request.headers.get('Authorization')",
        "secret = os.environ.get('SECRET')",
        "PASSWORD=$PASSWORD ./run.sh",
        "psql -U postgres -c 'select 1' # password=postgres",
        "npm install @types/node@18",
        "docker pull image@sha256:0123456789abcdef",
        "ssh ec2-user@54.1.2.3 && mail no-reply@corp.acme.com",
        'grep -c "-----BEGIN RSA PRIVATE KEY-----" ~/.ssh/id_rsa',
        "export TOKEN_PATH=/run/secrets/token1 SECRET_FILE=./s.txt API_KEY=$(cat key1)",
        "cat /home/www-data/x /home/user-access/y",
        "mkdir -p build && cp -p a b",
    ],
)
def test_leaves_ordinary_commands_alone(text):
    assert scrub(text) == (text, {})


# The rules and `scrub()` that SCRUBBER_VERSION stands for. Released models pin the version, so change both together
RULES_SHA256 = "049115e98f1ec49246f492e3adc9ff71bef473d4fb986b98f79c7f0f4d00d059"


def test_the_version_changes_with_the_rules():
    rules = "\n".join(f"{k}\t{p.pattern}\t{p.flags}" for k, p in scrub_module.PATTERNS.items())
    body = inspect.getsource(scrub).replace(f'"""{scrub.__doc__}"""', "")
    digest = hashlib.sha256((rules + "\n" + body).encode()).hexdigest()
    assert digest == RULES_SHA256, (
        "the scrub rules changed: set a new SCRUBBER_VERSION (it unpins the model releases), then update RULES_SHA256; "
        "if only comments inside scrub() changed, update RULES_SHA256 alone"
    )
    assert load(allow_stub=False).version == scrub_module.SCRUBBER_VERSION == "scrub-1d306be4c3ac"
