@echo off
rem Makes Blender load Stitcher straight from this folder.
rem Creates a folder link (junction), so no administrator rights are needed.
rem Safe to run again, for example after installing a new Blender version.
setlocal
set "SOURCE=%~dp0stitcher"
set "BASE=%APPDATA%\Blender Foundation\Blender"
set "LINKED="
set "PROBLEM="
if not exist "%SOURCE%\__init__.py" (
  echo Cannot find the stitcher folder next to this script.
  set "PROBLEM=1"
  goto :end
)
for /d %%D in ("%BASE%\*.*") do call :link "%%~D"
if not defined LINKED if not defined PROBLEM (
  echo No Blender settings folder found. Start Blender once, then run this again.
  set "PROBLEM=1"
)
:end
echo.
if defined LINKED echo In Blender: Edit, Preferences, Add-ons, search for Stitcher and tick it.
if not defined CI pause
if defined PROBLEM exit /b 1
exit /b 0

:link
set "ADDONS=%~1\scripts\addons"
set "TARGET=%ADDONS%\stitcher"
if not exist "%ADDONS%" mkdir "%ADDONS%"
if not exist "%TARGET%" goto :make
dir /b /al "%ADDONS%" 2>nul | findstr /x /i "stitcher" >nul
if errorlevel 1 (
  echo %~nx1: a real "stitcher" folder is already there, so nothing was changed:
  echo   %TARGET%
  echo   It may be an older copy worth keeping. Move it somewhere safe, then run this again.
  set "PROBLEM=1"
  exit /b
)
rem An existing link: remove only the link, never what it points to.
rmdir "%TARGET%"
:make
mklink /J "%TARGET%" "%SOURCE%" >nul
if errorlevel 1 (
  echo %~nx1: could not create the link.
  set "PROBLEM=1"
  exit /b
)
echo %~nx1: linked.
set "LINKED=1"
exit /b
