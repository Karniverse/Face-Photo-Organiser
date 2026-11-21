@echo off
setlocal

:: Define Source (NAS UNC Path or Mapped Drive) and Destination (Local Folder)
set "SOURCE=E:\Downloads\Telegram Desktop"
set "DEST=photos"

:: Optional: Provide credentials if the NAS share is not already authenticated
:: net use "\\NAS_IP_OR_NAME\SharedFolder" /user:NAS_USERNAME NAS_PASSWORD

echo ==================================================
echo Moving files from NAS to Local Storage...
echo Source:      %SOURCE%
echo Destination: %DEST%
echo ==================================================

:: Run Robocopy
:: /MOVE : Moves files AND directories (deletes from source after copying)
:: /E    : Copies subdirectories, including empty ones
:: /Z    : Restartable mode (resumes if network connection drops)
:: /R:3  : Retries 3 times on failed transfers
:: /W:5  : Waits 5 seconds between retries
:: /NP   : No progress percentage displayed (keeps log clean)
:: /LOG+ : Appends log output to a text file (optional)

robocopy "%SOURCE%" "%DEST%" *.jpg *.jpeg *.png *.gif *.bmp *.webp *.heic *.raw *.mp4 *.mkv *.mov *.avi *.wmv *.flv /MOV /E /Z /R:3 /W:5 /NP

:: Check exit codes (Robocopy uses non-zero codes for successful copies)
if %ERRORLEVEL% GEQ 8 (
    echo [ERROR] Robocopy encountered critical errors.
) else (
    echo [SUCCESS] Transfer completed successfully.
)

:: Disconnect network share if credentials were used above
:: net use "\\NAS_IP_OR_NAME\SharedFolder" /delete /y

:: pause
endlocal