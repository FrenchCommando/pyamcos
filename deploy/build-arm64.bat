@echo off
rem Cross-build the arm64 image to a tar, from Windows, via Docker Engine inside WSL2 Ubuntu.
rem This is the ONLY supported build path for the Pi (its old Docker can't build this image
rem natively — see deploy/SETUP.md). The cos_core compile and the runtime layer run under arm64 emulation,
rem so expect a few minutes.
rem
rem The build context is `git archive HEAD`, NOT the working tree: the image then holds exactly the
rem committed files (LF endings, no __pycache__, no untracked files), and editing the tree while the
rem build runs cannot leak into it. The commit is stamped on the image as the
rem org.opencontainers.image.revision label; read it back with
rem   docker inspect -f "{{index .Config.Labels \"org.opencontainers.image.revision\"}}" pyamcos:arm64
rem
rem Prereqs (one-time WSL setup: Docker + buildx + the armbuilder builder + arm64 emulation) are in
rem deploy/SETUP.md step 0. Note: arm64 emulation (binfmt) is lost on every WSL shutdown and must be
rem re-registered — if this fails with "exec format error", run SETUP.md step 0's binfmt line first.
rem Runs as claudeuser without sudo: claudeuser is in WSL's docker group (fit-service SETUP.md step 0).
rem --builder armbuilder is explicit so a missing builder fails instead of silently using
rem the default (amd64-only) one.
setlocal

for /f %%l in ('git status --porcelain') do (
    echo Uncommitted or untracked changes: commit them first, the image is built from HEAD.
    exit /b 1
)
for /f %%c in ('git rev-parse HEAD') do set COMMIT=%%c

if not exist build mkdir build
git -c core.autocrlf=false archive --format=tar -o build\context.tar HEAD || exit /b 1

wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/Martial/pyamcos && docker buildx build --builder armbuilder --platform linux/arm64 --label org.opencontainers.image.revision=%COMMIT% -t pyamcos:arm64 -o type=docker,dest=pyamcos-arm64.tar - < build/context.tar"
set RESULT=%ERRORLEVEL%
del build\context.tar
if %RESULT% neq 0 exit /b %RESULT%
echo Built pyamcos-arm64.tar from commit %COMMIT%
