try:
    from openenv.core.env_server.http_server import create_app

    from ..models import LiarsDiceAction, LiarsDiceObservation
    from .liarsdice_environment import LiarsDiceEnvironment
except ImportError:
    from models import LiarsDiceAction, LiarsDiceObservation
    from openenv.core.env_server.http_server import create_app
    from server.liarsdice_environment import LiarsDiceEnvironment


def create_liarsdice_environment():
    import os

    seed = os.getenv("LIARSDICE_SEED")
    return LiarsDiceEnvironment(
        mode=os.getenv("LIARSDICE_MODE", "self_play"),
        opponent=os.getenv("LIARSDICE_OPPONENT", "random"),
        seed=None if seed in (None, "") else int(seed),
    )


app = create_app(
    create_liarsdice_environment,
    LiarsDiceAction,
    LiarsDiceObservation,
    env_name="liarsdice_openenv",
    max_concurrent_envs=8,
)


def main():
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
