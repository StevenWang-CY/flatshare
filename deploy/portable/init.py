"""Create a private single-node gateway configuration on Linux or macOS."""

import argparse
import hashlib
import json
import secrets
import tempfile
from pathlib import Path


def initialize(directory: Path, port: int) -> None:
    """Publish the credentials and their matching configuration together, once."""
    directory = directory.absolute()
    if directory.exists():
        raise ValueError(f"{directory} already exists; reuse its gateway.toml or choose a new path")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
        stage = Path(staging)
        for name in ("agents-key", "interactive-key", "metrics-key", "cache-salt-secret"):
            (stage / name).write_text(secrets.token_hex(32) + "\n")
            (stage / name).chmod(0o600)
        livekit_key, livekit_secret = secrets.token_hex(12), secrets.token_hex(32)
        livekit_env = stage / "livekit.env"
        livekit_env.write_text(
            f'LIVEKIT_KEYS="{livekit_key}: {livekit_secret}"\n'
            f"LIVEKIT_API_KEY={livekit_key}\nLIVEKIT_API_SECRET={livekit_secret}\n"
            "LIVEKIT_URL=ws://127.0.0.1:17880\n"
        )
        livekit_env.chmod(0o600)

        def digest(name: str) -> str:
            return hashlib.sha256((stage / name).read_bytes().strip()).hexdigest()

        values = {
            "upstream": "unix:" + str(directory / "engine.sock"),
            "voice_socket": str(directory / "gateway.sock"),
            "listen": f"127.0.0.1:{port}",
            "agents_digest": digest("agents-key"),
            "interactive_digest": digest("interactive-key"),
            "metrics_key": str(directory / "metrics-key"),
            "cache_secret": str(directory / "cache-salt-secret"),
        }
        template = Path(__file__).with_name("gateway.toml.in").read_text()
        (stage / "gateway.toml").write_text(
            template.format_map(
                {name: json.dumps(value, ensure_ascii=False) for name, value in values.items()}
            )
        )
        stage.rename(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="a new directory for the keys and sockets")
    parser.add_argument("--port", type=int, default=18080, help="coding agents' loopback port")
    args = parser.parse_args()
    try:
        initialize(args.directory, args.port)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(args.directory.absolute() / "gateway.toml")
