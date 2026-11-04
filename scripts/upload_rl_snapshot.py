"""Run on VPS after uv sync --frozen; never on A6000 via SSH."""

from gx.rl1.upload import main

if __name__ == "__main__":
    main()
