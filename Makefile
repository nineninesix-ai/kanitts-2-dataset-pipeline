# ==============================================================================
#   WavLM & Nano Codec Data Pipeline
#   NINENINESIX
# ==============================================================================

VENV        := venv
PYTHON      := $(VENV)/bin/python3
PIP         := $(VENV)/bin/pip
HF_CLI      := $(VENV)/bin/hf

# ANSI colors
RED    := \033[0;31m
GREEN  := \033[0;32m
YELLOW := \033[1;33m
BLUE   := \033[0;34m
MAGENTA:= \033[0;35m
CYAN   := \033[0;36m
BOLD   := \033[1m
NC     := \033[0m

define LOGO
@echo ""
@printf "$(CYAN)$(BOLD)===============================================\n$(NC)"
@printf "$(CYAN)$(BOLD)          N I N E N I N E S I X  😼\n$(NC)"
@printf "$(CYAN)$(BOLD)===============================================\n$(NC)"
@printf "$(MAGENTA)\n"
@printf "          /\\_/\\  \n"
@printf "         ( -.- )───┐\n"
@printf "          > ^ <    │\n"
@printf "$(CYAN)===============================================\n$(NC)"
@echo ""
endef

define ok
	@printf "$(GREEN)✅  $(1)$(NC)\n"
endef

define info
	@printf "$(YELLOW)ℹ️   $(1)$(NC)\n"
endef

define err
	@printf "$(RED)❌  $(1)$(NC)\n"
endef

define section
	@echo ""
	@printf "$(BOLD)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n$(NC)"
	@printf "$(BOLD)  $(1)\n$(NC)"
	@printf "$(BOLD)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n$(NC)"
endef

# ==============================================================================
.DEFAULT_GOAL := help

.PHONY: help install login run clean

# ==============================================================================
help:
	$(LOGO)
	@printf "$(GREEN)$(BOLD)╔════════════════════════════════════════════════════════════╗\n$(NC)"
	@printf "$(GREEN)$(BOLD)║        Nano Codec Data Pipeline  —  Commands               ║\n$(NC)"
	@printf "$(GREEN)$(BOLD)╚════════════════════════════════════════════════════════════╝\n$(NC)"
	@echo ""
	@printf "  $(CYAN)$(BOLD)make install$(NC)   — Create venv and install all dependencies\n"
	@printf "  $(CYAN)$(BOLD)make login$(NC)     — Authenticate with Hugging Face (uses venv)\n"
	@printf "  $(CYAN)$(BOLD)make run$(NC)       — Run the pipeline  (uses venv)\n"
	@printf "  $(CYAN)$(BOLD)make clean$(NC)     — Remove the venv directory\n"
	@printf "  $(CYAN)$(BOLD)make help$(NC)      — Show this message\n"
	@echo ""
	@printf "$(YELLOW)Quick start:$(NC)\n"
	@printf "  $(GREEN)make install$(NC)  →  $(GREEN)make login$(NC)  →  edit $(GREEN)config.yaml$(NC)  →  $(GREEN)make run$(NC)\n"
	@echo ""

# ==============================================================================
install:
	$(LOGO)
	@printf "$(GREEN)$(BOLD)╔════════════════════════════════════════════════════════════╗\n$(NC)"
	@printf "$(GREEN)$(BOLD)║        Nano Codec Data Pipeline  —  Setup                  ║\n$(NC)"
	@printf "$(GREEN)$(BOLD)╚════════════════════════════════════════════════════════════╝\n$(NC)"

	$(call section,Step 1: Checking Python)
	@command -v python3 > /dev/null 2>&1 || \
		(printf "$(RED)❌  python3 not found. Please install Python 3.10+$(NC)\n" && exit 1)
	@PYVER=$$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"); \
	MINOR=$$(python3 -c "import sys; print(sys.version_info.minor)"); \
	printf "$(YELLOW)ℹ️   Found Python $$PYVER$(NC)\n"; \
	if [ "$$MINOR" -ge 10 ]; then \
		printf "$(GREEN)✅  Python version is compatible (3.10+)$(NC)\n"; \
	else \
		printf "$(RED)❌  Python 3.10 or higher is required$(NC)\n"; exit 1; \
	fi

	$(call section,Step 2: Creating virtual environment)
	@if [ -d "$(VENV)" ]; then \
		printf "$(YELLOW)ℹ️   venv already exists — skipping creation$(NC)\n"; \
	else \
		printf "$(YELLOW)ℹ️   Creating venv...$(NC)\n"; \
		python3 -m venv $(VENV); \
		printf "$(GREEN)✅  Virtual environment created$(NC)\n"; \
	fi

	$(call section,Step 3: Upgrading pip)
	@$(PIP) install --upgrade pip --quiet
	$(call ok,pip upgraded)

	$(call section,Step 4: Installing PyTorch)
	$(call info,Installing torch + torchaudio...)
	@$(PIP) install torch torchaudio
	$(call ok,PyTorch installed)

	$(call section,Step 5: Installing dependencies)
	$(call info,This may take a few minutes...)
	@$(PIP) install \
		omegaconf \
		numpy \
		safetensors \
		librosa \
		soundfile \
		tqdm \
		huggingface_hub \
		"nemo_toolkit[tts]==2.4.0" \
		scikit-learn \
		umap-learn \
		hdbscan \

	@$(PIP) install -U "datasets==4.8.2"
	@$(PIP) install torchcodec
	@$(PIP) install -U "transformers==4.56.0"
	$(call ok,All dependencies installed)

	@echo ""
	@printf "$(GREEN)$(BOLD)╔════════════════════════════════════════════════════════════╗\n$(NC)"
	@printf "$(GREEN)$(BOLD)║               Setup Complete! 🎉                           ║\n$(NC)"
	@printf "$(GREEN)$(BOLD)╚════════════════════════════════════════════════════════════╝\n$(NC)"
	@echo ""
	@printf "$(BOLD)Next steps:$(NC)\n"
	@echo ""
	@printf "  $(YELLOW)1.$(NC) Login to Hugging Face:\n"
	@printf "     $(GREEN)make login$(NC)\n"
	@echo ""
	@printf "  $(YELLOW)2.$(NC) Configure your pipeline:\n"
	@printf "     $(GREEN)nano config.yaml$(NC)\n"
	@echo ""
	@printf "  $(YELLOW)3.$(NC) Run the pipeline:\n"
	@printf "     $(GREEN)make run$(NC)\n"
	@echo ""

# ==============================================================================
login:
	$(call section,Hugging Face Login)
	$(call info,You'll need a token from https://huggingface.co/settings/tokens)
	@echo ""
	@git config --global credential.helper store
	@$(HF_CLI) auth login

# ==============================================================================
run:
	$(call section,Running pipeline)
	$(call info,Starting main.py via venv...)
	@echo ""
	@$(PYTHON) main.py

# ==============================================================================
clean:
	$(call section,Cleaning up)
	@if [ -d "$(VENV)" ]; then \
		rm -rf $(VENV); \
		printf "$(GREEN)✅  venv removed$(NC)\n"; \
	else \
		printf "$(YELLOW)ℹ️   Nothing to clean$(NC)\n"; \
	fi
	@echo ""