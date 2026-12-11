@echo off
REM One-time setup for Windows.
echo ==^> checking ffmpeg
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo     installing ffmpeg via winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    echo.
    echo     IMPORTANT: close this window and open a NEW terminal, then run install.bat again.
    pause
    exit /b
) else (
    echo     ffmpeg present
)

echo ==^> installing openai-whisper
python -m pip install -U openai-whisper

echo ==^> verifying
ffmpeg -version 2>&1 | findstr /B "ffmpeg version"
python -c "import whisper; print('whisper ok')"
echo.
echo Done.  Try:  python transcribe.py yourvideo.mp4
pause
