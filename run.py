#!/usr/bin/env python3
"""Launch the Living Mind local web lab."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("living_mind.server:app", host="127.0.0.1", port=8787, reload=False)
