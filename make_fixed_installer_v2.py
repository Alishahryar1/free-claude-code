 import base64
 import pathlib
 import textwrap
 
 script = textwrap.dedent("""
 #!/bin/bash
 # ============================================================
 # Free Claude Code - Instalador para iMac 2010 (macOS Sonoma via OpenCore)
 # Intel Core i3 (2 nucleos), 16GB RAM, ATI Radeon HD 4670
 # ============================================================
 
 set -euo pipefail
 
 RED="\033[0;31m"
 GREEN="\033[0;32m"
 YELLOW="\033[1;33m"
 BLUE="\033[0;34m"
 NC="\033[0m"
 
 log_info() { echo -e "${BLUE}[INFO]${NC} $*"; }
 log_ok()   { echo -e "${GREEN}[OK]${NC} $*"; }
 log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
 log_err()  { echo -e "${RED}[ERROR]${NC} $*"; }
 
 if [[ "$(uname -s)" != "Darwin" ]]; then
     log_err "Este script solo funciona en macOS"
     exit 1
 fi
 
 # Detectar arquitectura
 ARCH=$(uname -m)
 if [[ "$ARCH" == "arm64" ]]; then
     HOMEBREW_PREFIX="/opt/homebrew"
     log_info "Arquitectura detectada: Apple Silicon (arm64)"
 else
     HOMEBREW_PREFIX="/usr/local"
     log_info "Arquitectura detectada: Intel (x86_64) - usando $HOMEBREW_PREFIX"
 fi
 
 log_info "============================================================"
 log_info "  Free Claude Code - Instalador iMac 2010 (macOS Sonoma)"
 log_info "============================================================"
 echo
 
 log_info "Verificando Homebrew..."
 if ! command -v brew &> /dev/null; then
     log_warn "Homebrew no encontrado. Instalando manualmente para $ARCH..."
     
     # Para Intel, instalar Homebrew descargando el tarball directamente
     # Esto evita las validaciones del script install.sh que rechazan hardware antiguo
     if [[ "$ARCH" == "x86_64" ]]; then
         log_info "Descargando Homebrew (tarball portable) para Intel x86_64..."
         
         # Crear directorio de Homebrew
         sudo mkdir -p "$HOMEBREW_PREFIX/Homebrew"
         sudo chown -R "$(whoami):admin" "$HOMEBREW_PREFIX/Homebrew"
         
         # Descargar y extraer Homebrew desde GitHub (versión portable)
         # Usamos el tarball del repo brew que es lo que usa el instalador oficial
         curl -fsSL "https://github.com/Homebrew/brew/tarball/master" | tar xz -C "$HOMEBREW_PREFIX/Homebrew" --strip-components=1
         
         # Crear symlinks en bin
         mkdir -p "$HOMEBREW_PREFIX/bin"
         ln -sf "$HOMEBREW_PREFIX/Homebrew/bin/brew" "$HOMEBREW_PREFIX/bin/brew"
         
         # Configurar entorno
         eval "$("$HOMEBREW_PREFIX/bin/brew" shellenv)"
         
         # Verificar instalación
         if command -v brew &> /dev/null; then
             log_ok "Homebrew instalado manualmente: $(brew --version | head -1)"
         else
             log_err "Falló la instalación manual de Homebrew"
             exit 1
         fi
     else
         # Apple Silicon - instalación normal con script oficial
         log_info "Usando instalador oficial para Apple Silicon..."
         /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
         if [[ -f "/opt/homebrew/bin/brew" ]]; then
             eval "$(/opt/homebrew/bin/brew shellenv)"
         fi
     fi
 else
     log_ok "Homebrew ya instalado: $(brew --version | head -1)"
     # Asegurar que el entorno está configurado
     eval "$("$HOMEBREW_PREFIX/bin/brew" shellenv)"
 fi
 
 log_info "Instalando Python 3.13..."
 if brew list python@3.13 &> /dev/null; then
     log_ok "Python 3.13 ya instalado"
 else
     brew install python@3.13
     log_ok "Python 3.13 instalado"
 fi
 
 PYTHON_BIN="$(brew --prefix python@3.13)/bin/python3.13"
 if [[ ! -x "$PYTHON_BIN" ]] && [[ "$ARCH" == "arm64" ]]; then
     PYTHON_BIN="$(which python3.13)"
 fi
 log_info "Python: $($PYTHON_BIN --version)"
 
 log_info "Instalando uv..."
 if ! command -v uv &> /dev/null; then
     curl -LsSf https://astral.sh/uv/install.sh | sh
     export PATH="$HOME/.local/bin:$PATH"
     log_ok "uv instalado"
 else
     log_ok "uv ya instalado: $(uv --version)"
 fi
 
 REPO_DIR="$HOME/free-claude-code"
 REPO_URL="https://github.com/MartinKwiq/free-claude-code.git"
 
 log_info "Clonando repositorio desde $REPO_URL..."
 if [[ -d "$REPO_DIR" ]]; then
     log_warn "Directorio $REPO_DIR ya existe. Actualizando..."
     cd "$REPO_DIR"
     git pull origin main
 else
     git clone "$REPO_URL" "$REPO_DIR"
     cd "$REPO_DIR"
 fi
 
 log_ok "Repositorio en: $REPO_DIR"
 
 log_info "Creando entorno virtual e instalando dependencias..."
 $PYTHON_BIN -m venv .venv
 source .venv/bin/activate
 
 .venv/bin/pip install --upgrade pip
 .venv/bin/pip install uv
 
 log_info "Instalando free-claude-code (esto puede tardar unos minutos)..."
 .venv/bin/uv pip install -e .
 
 log_ok "Dependencias instaladas correctamente"
 
 CONFIG_DIR="$HOME/.fcc"
 mkdir -p "$CONFIG_DIR"
 
 SETTINGS_FILE="$CONFIG_DIR/settings.env"
 
 log_info "Creando configuracion optimizada para iMac 2010 (2 nucleos)..."
 
 cat > "$SETTINGS_FILE" << 'EOF'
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
 
 BIN_DIR="$HOME/.local/bin"
 mkdir -p "$BIN_DIR"
 
 cat > "$BIN_DIR/fcc-server" << 'EOF'
 #!/bin/bash
 cd "$HOME/free-claude-code"
 source .venv/bin/activate
 export $(grep -v '^#' "$HOME/.fcc/settings.env" | xargs)
 exec python -m free_claude_code.cli.entrypoints serve
 EOF
 chmod +x "$BIN_DIR/fcc-server"
 
 cat > "$BIN_DIR/fcc-claude" << 'EOF'
 #!/bin/bash
 cd "$HOME/free-claude-code"
 source .venv/bin/activate
 export $(grep -v '^#' "$HOME/.fcc/settings.env" | xargs)
 exec python -m free_claude_code.cli.launchers.claude launch "$@"
 EOF
 chmod +x "$BIN_DIR/fcc-claude"
 
 cat > "$BIN_DIR/fcc-codex" << 'EOF'
 #!/bin/bash
 cd "$HOME/free-claude-code"
 source .venv/bin/activate
 export $(grep -v '^#' "$HOME/.fcc/settings.env" | xargs)
 exec python -m free_claude_code.cli.launchers.codex launch "$@"
 EOF
 chmod +x "$BIN_DIR/fcc-codex"
 
 cat > "$BIN_DIR/fcc-doctor" << 'EOF'
 #!/bin/bash
 cd "$HOME/free-claude-code"
 source .venv/bin/activate
 export $(grep -v '^#' "$HOME/.fcc/settings.env" | xargs)
 exec python -m free_claude_code.cli.entrypoints doctor
 EOF
 chmod +x "$BIN_DIR/fcc-doctor"
 
 log_ok "Scripts de lanzamiento creados en: $BIN_DIR"
 
 SHELL_RC=""
 if [[ -f "$HOME/.zshrc" ]]; then
     SHELL_RC="$HOME/.zshrc"
 elif [[ -f "$HOME/.bash_profile" ]]; then
     SHELL_RC="$HOME/.bash_profile"
 elif [[ -f "$HOME/.bashrc" ]]; then
     SHELL_RC="$HOME/.bashrc"
 fi
 
 if [[ -n "$SHELL_RC" ]]; then
     if ! grep -q '.local/bin' "$SHELL_RC" 2>/dev/null; then
         echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$SHELL_RC"
         log_ok "Agregado ~/.local/bin al PATH en $SHELL_RC"
     else
         log_ok "~/.local/bin ya esta en PATH"
     fi
 fi
 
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
 log_info "El servidor correra en: http://localhost:8082"
 log_info "Admin UI: http://localhost:8082/admin"
 echo
 log_warn "NOTA: Esta build SOLO soporta NVIDIA NIM para Whisper."
 log_warn "La transcripcion local (CPU/CUDA) requiere instalar torch/transformers"
 log_warn "que son muy pesados para tu iMac 2010."
 """)
 
 encoded = base64.b64encode(script.encode('utf-8')).decode('ascii')
 pathlib.Path("installer_b64_fixed_v2.txt").write_text(encoded)
 print("Base64 guardado, longitud:", len(encoded))
