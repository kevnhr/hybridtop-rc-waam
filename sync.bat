@echo off
title Git Sync - HybridTop RC
echo --- Iniciando Sincronizacion ---
git pull
git status
set /p msg="Mensaje del commit (opcional): "
if "%msg%"=="" set msg="Update %date% %time%"
git add .
git commit -m "%msg%"
git push
echo --- Sincronizacion Finalizada ---
pause
