@echo off
cd /d "%~dp0"
echo Running BlinkMe 8 GB CPU Benchmark (close other apps for realistic numbers)...
uv run python scripts/benchmark_8gb.py
echo.
echo Results saved to benchmark_results.txt
pause
