#!/bin/bash
# ============================================================
# Free Claude Code - Instalador para iMac 2010 (macOS Sonoma via OpenCore)
# Intel Core i3 (2 nucleos), 16GB RAM, ATI Radeon HD 4670
# ============================================================

set -euo pipefail

RED="[0;31m"
GREEN="[0;32m"
YELLOW="[1;33m"
BLUE="[0;34m"
NC="[0m"

log_info() { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok()   { echo -e "${GREEN}[OK]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()  { echo -e "${RED}[ERROR]${NC} $*"; }

if [[ "$(uname -s)" != "Darwin" ]]; then
    log_err "Este script solo funciona en macOS"
    exit 1
fi

# Detectar arquitectura y modelo de CPU
ARCH=$(uname -m)
CPU_MODEL=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Desconocido")
log_info "Arquitectura: $ARCH"
log_info "CPU: $CPU_MODEL"

# Verificar instrucciones disponibles (SSE4.2, AVX, etc.)
if [[ "$ARCH" == "x86_64" ]]; then
    log_info "Verificando instrucciones CPU..."
    sysctl -n machdep.cpu.features machdep.cpu.leaf7_features 2>/dev/null | tr "," "
" | grep -E "(SSE4|AVX|FMA)" | head -10 | while read line; do
        log_info "  $line"
    done
fi

log_info "============================================================"
log_info "  Free Claude Code - Instalador iMac 2010 (macOS Sonoma)"
log_info "============================================================"
echo

# ============================================================
# FASE 1: Python 3.13 - Instalacion SIN Homebrew
# ============================================================
log_info "FASE 1: Buscando Python 3.13..."

# Funcion para probar si un python3.13 funciona
test_python() {
    local py="$1"
    if [[ -x "$py" ]]; then
        if "$py" -c "import sys; sys.exit(0 if sys.version_info >= (3,13) else 1)" 2>/dev/null; then
            echo "$py"
            return 0
        fi
    fi
    return 1
}

# Buscar Python 3.13 en ubicaciones conocidas
PYTHON_BIN=""
for candidate in     "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13"     "/usr/local/bin/python3.13"     "/opt/homebrew/bin/python3.13"     "/opt/local/bin/python3.13"     "$(which python3.13 2>/dev/null)"     "$(which python3 2>/dev/null)"; do
    if result=$(test_python "$candidate"); then
        PYTHON_BIN="$result"
        break
    fi
done

if [[ -n "$PYTHON_BIN" ]]; then
    log_ok "Python 3.13 encontrado: $PYTHON_BIN ($($PYTHON_BIN --version))"
else
    log_warn "Python 3.13 no encontrado. Descargando instalador oficial desde python.org..."
    
    # Descargar Python 3.13.x mas reciente para macOS 10.13+ (universal2 funciona en Intel)
    PYTHON_VERSION="3.13.1"
    PYTHON_URL="https://www.python.org/ftp/python/${PYTHON_VERSION}/python-${PYTHON_VERSION}-macos11.pkg"
    PKG_PATH="/tmp/python-${PYTHON_VERSION}-macos11.pkg"
    
    log_info "Descargando Python ${PYTHON_VERSION} desde python.org..."
    if curl -fsSL -o "$PKG_PATH" "$PYTHON_URL"; then
        log_ok "Descarga completada"
        log_info "Instalando Python (requiere sudo)..."
        if sudo installer -pkg "$PKG_PATH" -target /; then
            log_ok "Python ${PYTHON_VERSION} instalado"
            PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13"
            # Verificar que funciona
            if ! test_python "$PYTHON_BIN" >/dev/null; then
                log_err "Python instalado pero no pasa la prueba de version"
                exit 1
            fi
        else
            log_err "Fallo la instalacion del paquete Python"
            exit 1
        fi
        rm -f "$PKG_PATH"
    else
        log_err "No se pudo descargar Python desde python.org"
        log_info "Intentando alternativa: python-3.13.1-macosx10.9.pkg (legacy)..."
        PYTHON_URL_LEGACY="https://www.python.org/ftp/python/3.13.1/python-3.13.1-macosx10.9.pkg"
        if curl -fsSL -o "$PKG_PATH" "$PYTHON_URL_LEGACY" && sudo installer -pkg "$PKG_PATH" -target /; then
            log_ok "Python 3.13.1 (legacy) instalado"
            PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13"
            rm -f "$PKG_PATH"
        else
            log_err "No se pudo instalar Python 3.13"
            exit 1
        fi
    fi
fi

# Verificar que el Python seleccionado arranca sin "Illegal instruction"
log_info "Probando runtime de Python..."
if ! "$PYTHON_BIN" -c 'import sys, platform; print(f"OK: {sys.version} en {platform.machine()}")'; then
    log_err "Python fallo al ejecutarse (posible Illegal instruction)"
    exit 1
fi
log_ok "Python runtime OK"

# ============================================================
# FASE 2: uv - Instalacion SIN Homebrew
# ============================================================
log_info "FASE 2: Verificando uv..."

# Buscar uv en ubicaciones conocidas
UV_BIN=""
for candidate in     "$HOME/.local/bin/uv"     "/usr/local/bin/uv"     "/opt/homebrew/bin/uv"     "/opt/local/bin/uv"     "$(which uv 2>/dev/null)"; do
    if [[ -x "$candidate" ]]; then
        UV_BIN="$candidate"
        break
    fi
done

if [[ -n "$UV_BIN" ]]; then
    log_ok "uv encontrado: $UV_BIN ($($UV_BIN --version))"
else
    log_warn "uv no encontrado. Instalando via script oficial..."
    # El script oficial de uv NO usa Homebrew y funciona en cualquier macOS
    if curl -LsSf https://astral.sh/uv/install.sh | sh; then
        UV_BIN="$HOME/.local/bin/uv"
        export PATH="$HOME/.local/bin:$PATH"
        log_ok "uv instalado: $($UV_BIN --version)"
    else
        log_err "Fallo la instalacion de uv"
        exit 1
    fi
fi

# ============================================================
# FASE 3: Clonar/actualizar repositorio
# ============================================================
REPO_DIR="$HOME/free-claude-code"
REPO_URL="https://github.com/MartinKwiq/free-claude-code.git"

log_info "FASE 3: Clonando/actualizando repositorio..."
if [[ -d "$REPO_DIR/.git" ]]; then
    log_info "Repositorio existe, actualizando..."
    cd "$REPO_DIR"
    git pull origin main
else
    log_info "Clonando repositorio..."
    git clone "$REPO_URL" "$REPO_DIR"
    cd "$REPO_DIR"
fi
log_ok "Repositorio en: $REPO_DIR"

# ============================================================
# FASE 4: Entorno virtual e instalar dependencias
# ============================================================
log_info "FASE 4: Creando entorno virtual e instalando dependencias..."

# Usar el Python encontrado para crear venv
if [[ -d ".venv" ]]; then
    log_info "Entorno virtual existente, verificando..."
    # Verificar que usa el Python correcto
    if [[ -f ".venv/pyvenv.cfg" ]]; then
        VENV_PYTHON=".venv/bin/python"
        if ! test_python "$VENV_PYTHON" >/dev/null; then
            log_warn "Venv usa Python incompatible, recreando..."
            rm -rf .venv
        fi
    fi
fi

if [[ ! -d ".venv" ]]; then
    log_info "Creando entorno virtual con $PYTHON_BIN..."
    "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate

# Verificar Python en venv
VENV_PY=".venv/bin/python"
if ! test_python "$VENV_PY" >/dev/null; then
    log_err "Python en venv no es 3.13+"
    exit 1
fi
log_ok "Venv Python: $($VENV_PY --version)"

# Actualizar pip y uv en el venv
log_info "Actualizando pip y uv en venv..."
"$VENV_PY" -m pip install --upgrade pip --quiet
"$VENV_PY" -m pip install uv --quiet

# Instalar dependencias del proyecto
log_info "Instalando free-claude-code (esto puede tardar unos minutos)..."
.venv/bin/uv pip install -e .

log_ok "Dependencias instaladas correctamente"

# ============================================================
# FASE 5: Configuracion optimizada para iMac 2010 (2 nucleos)
# ============================================================
CONFIG_DIR="$HOME/.fcc"
mkdir -p "$CONFIG_DIR"

SETTINGS_FILE="$CONFIG_DIR/settings.env"

log_info "Creando configuracion optimizada para iMac 2010 (2 nucleos)..."

cat > "$SETTINGS_FILE" << "EOF"
# ============================================================
# Free Claude Code - Configuracion para iMac 2010
# Intel Core i3 (2 nucleos), 16GB RAM, macOS Sonoma
# ============================================================

MODEL=nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_NIM_API_KEY=TU_API_KEY_AQUI

WHISPER_DEVICE=nvidia_nim
WHISPER_MODEL=openai/whisper-large-v3
VOICE_NOTE_ENABLED=false

PROVIDER_RATE_LIMIT=1
PROVIDER_RATE_WINDOW=2
PROVIDER_MAX_CONCURRENCY=1
PROVIDER_MAX_ATTEMPTS=2

HTTP_READ_TIMEOUT=180.0
HTTP_WRITE_TIMEOUT=60.0
HTTP_CONNECT_TIMEOUT=30.0

HOST=0.0.0.0
PORT=8082
FCC_OPEN_BROWSER=false
LOG_LEVEL=INFO

PROXY_AUTH_ENABLED=false
ANTHROPIC_AUTH_TOKEN=freecc

MESSAGING_PLATFORM=none
EOF

log_ok "Configuracion creada en: $SETTINGS_FILE"
log_warn "IMPORTANTE: Edita $SETTINGS_FILE y agrega tu NVIDIA_NIM_API_KEY"
log_warn "Obten tu key gratis en: https://build.nvidia.com/settings/api-keys"

# ============================================================
# FASE 6: Scripts de lanzamiento
# ============================================================
BIN_DIR="$HOME/.local/bin"
mkdir -p "$BIN_DIR"

cat > "$BIN_DIR/fcc-server" << "EOF"
#!/bin/bash
cd "$HOME/free-claude-code"
source .venv/bin/activate
export $(grep -v "^#" "$HOME/.fcc/settings.env" | xargs)
exec python -m free_claude_code.cli.entrypoints serve
EOF
chmod +x "$BIN_DIR/fcc-server"

cat > "$BIN_DIR/fcc-claude" << "EOF"
#!/bin/bash
cd "$HOME/free-claude-code"
source .venv/bin/activate
export $(grep -v "^#" "$HOME/.fcc/settings.env" | xargs)
exec python -m free_claude_code.cli.launchers.claude launch "$@"
EOF
chmod +x "$BIN_DIR/fcc-claude"

cat > "$BIN_DIR/fcc-codex" << "EOF"
#!/bin/bash
cd "$HOME/free-claude-code"
source .venv/bin/activate
export $(grep -v "^#" "$HOME/.fcc/settings.env" | xargs)
exec python -m free_claude_code.cli.launchers.codex launch "$@"
EOF
chmod +x "$BIN_DIR/fcc-codex"

cat > "$BIN_DIR/fcc-doctor" << "EOF"
#!/bin/bash
cd "$HOME/free-claude-code"
source .venv/bin/activate
export $(grep -v "^#" "$HOME/.fcc/settings.env" | xargs)
exec python -m free_claude_code.cli.entrypoints doctor
EOF
chmod +x "$BIN_DIR/fcc-doctor"

log_ok "Scripts de lanzamiento creados en: $BIN_DIR"

# ============================================================
# FASE 7: PATH en shell
# ============================================================
SHELL_RC=""
if [[ -f "$HOME/.zshrc" ]]; then
    SHELL_RC="$HOME/.zshrc"
elif [[ -f "$HOME/.bash_profile" ]]; then
    SHELL_RC="$HOME/.bash_profile"
elif [[ -f "$HOME/.bashrc" ]]; then
    SHELL_RC="$HOME/.bashrc"
fi

if [[ -n "$SHELL_RC" ]]; then
    if ! grep -q ".local/bin" "$SHELL_RC" 2>/dev/null; then
        echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$SHELL_RC"
        log_ok "Agregado ~/.local/bin al PATH en $SHELL_RC"
    else
        log_ok "~/.local/bin ya esta en PATH"
    fi
fi

# ============================================================
# RESUMEN FINAL
# ============================================================
echo
log_info "============================================================"
log_info "  INSTALACION COMPLETADA"
log_info "============================================================"
echo
log_info "Proximos pasos:"
echo "  1. Edita la configuracion y agrega tu NVIDIA NIM API Key:"
echo "     nano $SETTINGS_FILE"
echo
echo "  2. Obten tu API Key gratis en:"
echo "     https://build.nvidia.com/settings/api-keys"
echo
echo "  3. Reinicia tu terminal o ejecuta:"
echo "     source $SHELL_RC"
echo
echo "  4. Prueba la instalacion:"
echo "     fcc-doctor"
echo
echo "  5. Inicia el servidor:"
echo "     fcc-server"
echo
echo "  6. En otra terminal, usa Claude Code o Codex:"
echo "     fcc-claude"
echo "     fcc-codex"
echo
log_info "El servidor corriera en: http://localhost:8082"
log_info "Admin UI: http://localhost:8082/admin"
echo
log_ok "============================================================"
log_ok "  ¡LISTO! Ahora:"
log_ok "============================================================"
echo
log_info "  1. Inicia el servidor (SIN necesitar API key todavía):"
echo "     fcc-server"
echo
log_info "  2. Abre el Admin UI en tu navegador:"
echo "     http://localhost:8082/admin"
echo
log_info "  3. En la UI web -> Settings -> NVIDIA NIM -> pega tu API Key"
log_info "     (Consiguela gratis en: https://build.nvidia.com/settings/api-keys)"
echo
log_info "  4. Activa 'Voice Notes' si quieres transcripcion de voz"
echo
log_info "  5. En OTRA terminal, usa Claude Code o Codex:"
echo "     fcc-claude"
echo "     fcc-codex"
echo
log_warn "NOTA: Voice notes no funcionara hasta que pongas la API key en Admin UI."
log_warn "      El servidor arranca sin key (voice desactivado por defecto)."
