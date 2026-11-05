from uvicorn import run


def main() -> None:
    run(
        "mnemopg.api.app:app",
        host = "0.0.0.0",
        port = 8000,
        reload = True
    )