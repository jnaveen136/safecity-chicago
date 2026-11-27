#!/bin/bash
# Render / container start: artifacts/ (risk grid, walk graph arrays, maps) are in the repo,
# so no large download is needed at startup any more.
exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
