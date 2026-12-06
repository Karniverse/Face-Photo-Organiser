@echo off
setlocal enabledelayedexpansion

:: ==========================================
:: CONFIGURATION
:: ==========================================
set "SOURCE_DIR=%~dp0/sorted_photos"
set "FOLDER_A=%SOURCE_DIR%Folder_A"
set "FOLDER_B=%SOURCE_DIR%Folder_B"

:: Comma-separated list of predefined folder names (case-insensitive)
:: Do NOT put spaces after commas unless the folder name actually starts with a space
set "PREDEFINED_NAMES=ADRIA RAE"
:: ==========================================

:: Create destination folders if they don't exist
if not exist "%FOLDER_A%" mkdir "%FOLDER_A%"
if not exist "%FOLDER_B%" mkdir "%FOLDER_B%"

:: Loop through all directories inside SOURCE_DIR
for /d %%D in ("%SOURCE_DIR%*") do (
    set "DIR_NAME=%%~nxD"
    set "FULL_PATH=%%~fD"
    
    :: Skip Folder_A and Folder_B so they don't move into themselves
    if /i not "!FULL_PATH!"=="%FOLDER_A%" if /i not "!FULL_PATH!"=="%FOLDER_B%" (
        set "MATCH_FOUND=false"
        
        :: Replace commas with quotes/spaces so FOR loops over exact comma-separated items
        set "PARSE_LIST="%PREDEFINED_NAMES:,=","%"
        
        for %%P in (!PARSE_LIST!) do (
            if /i "!DIR_NAME!"=="%%~P" (
                set "MATCH_FOUND=true"
            )
        )
        
        :: Move to Folder A if true, Folder B if false
        if "!MATCH_FOUND!"=="true" (
            echo [MATCH] Moving "!DIR_NAME!" to Folder_A
            move "%%~fD" "%FOLDER_A%\" >nul
        ) else (
            echo [OTHER] Moving "!DIR_NAME!" to Folder_B
            move "%%~fD" "%FOLDER_B%\" >nul
        )
    )
)

echo.
echo Done!
pause