@echo off
setlocal

cls

::robocopy "\\orangepizero2w\OPI-Home\Telebot\Downloads" "photos" /MOV /E /Z /R:3 /W:5 /NP

:: 1. Run file transfer (ensure MoveFilesFromOPI.bat has no 'pause' inside it)
call "MoveFilesFromOCI.bat"

:: 1. Run file transfer (ensure MoveFilesFromTelegram.bat has no 'pause' inside it)
call "MoveFilesFromTelegram.bat"

:: 2. Activate virtual environment
call conda activate .\venv

:: 3. Run the Python script
python Detect.py

:: 4. Cleanup
call conda deactivate

pause
endlocal