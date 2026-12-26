@echo off
rem Brings this folder up to date from GitHub. Never overwrites local edits.
setlocal
cd /d "%~dp0"
where git >nul 2>nul || (echo Git for Windows is not installed. & goto :fail)
if exist ".git\" goto :update
echo First run: linking this folder to GitHub...
git init -b main || goto :fail
git remote add origin https://github.com/JacobDSiler/stitcher.git || goto :fail
:update
git fetch origin main || goto :fail
git rev-parse -q --verify HEAD >nul 2>nul && goto :pull
rem No history yet: adopt GitHub's, then write only the files missing here.
git reset -q origin/main
git checkout-index -a -q
git branch -q --set-upstream-to=origin/main main || goto :fail
goto :done
:pull
git merge --ff-only origin/main || goto :fail
:done
echo.
echo Up to date. Any files listed below differ from GitHub:
git status --short
if not defined CI pause
exit /b 0
:fail
echo.
echo Update did not finish. No local edits were overwritten.
if not defined CI pause
exit /b 1
