@echo off
:: Full reply-mode pipeline: anonymize -> reply pairs -> chat format + split -> fine-tune.
::
::   scripts\run_pipeline.bat "Your Name"
::
:: Expects your exports in data\raw\<Category>\ and your persona in data\persona.txt.
setlocal
cd /d "%~dp0.."

if "%~1"=="" (
    echo Usage: scripts\run_pipeline.bat "Your name as it appears in the WhatsApp exports"
    exit /b 1
)

echo ^>^>^> 1/4  Anonymizing chats
uv run python -m doppelbot.data.anonymize "%~1" || exit /b 1

echo ^>^>^> 2/4  Building message -^> reply pairs
uv run python -m doppelbot.data.build_reply_pairs || exit /b 1

echo ^>^>^> 3/4  Adding the persona prompt and holding out a test split
uv run python -m doppelbot.data.build_instruct || exit /b 1

echo ^>^>^> 4/4  Fine-tuning (about 4 hours on an RTX 4080 Super)
uv run doppelbot-train || exit /b 1

echo Done. Chat with it: uv run doppelbot-web  (or uv run doppelbot-chat in the terminal)
endlocal
