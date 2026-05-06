# git_sync.ps1
Write-Host "--- Sincronizando Proyecto con GitHub ---" -ForegroundColor Cyan

# 1. Traer cambios remotos por si trabajaste en otra PC
Write-Host "Recuperando cambios de GitHub..." -ForegroundColor Yellow
git pull

# 2. Mostrar estado actual
git status

# 3. Preguntar por el mensaje del commit
$message = Read-Host "Introduce el mensaje del commit (ej. 'Corregido error en FEM')"
if ([string]::IsNullOrWhiteSpace($message)) {
    $message = "Actualización automática: $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
}

# 4. Procesar cambios
git add .
git commit -m "$message"

# 5. Subir a GitHub
Write-Host "Subiendo cambios..." -ForegroundColor Green
git push

Write-Host "¡Sincronización completada!" -ForegroundColor Cyan
pause
