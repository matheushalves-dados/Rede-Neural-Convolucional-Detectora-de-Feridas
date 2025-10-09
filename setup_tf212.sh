#!/bin/bash
set -e

echo "==============================="
echo "🚀 Setup TensorFlow 2.12 (Python 3.9) no WSL"
echo "==============================="

# Atualiza pacotes
sudo apt update && sudo apt upgrade -y

# Instala dependências básicas
sudo apt install -y software-properties-common build-essential curl git

# Adiciona repositório com Python 3.9
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update

# Instala Python 3.9 + ferramentas
sudo apt install -y python3.9 python3.9-venv python3.9-dev

# Mostra versão
python3.9 --version

# Cria ambiente virtual
echo "➡️ Criando ambiente virtual em ~/tf212_env"
python3.9 -m venv ~/tf212_env

# Ativa o ambiente
source ~/tf212_env/bin/activate

# Atualiza pip
pip install --upgrade pip setuptools wheel

# Instala TensorFlow 2.12 e bibliotecas auxiliares
echo "➡️ Instalando TensorFlow 2.12 e dependências"
pip install tensorflow==2.12.0 optuna scikit-learn matplotlib pandas numpy

# Teste de instalação
python - <<'EOF'
import tensorflow as tf
print("✅ TensorFlow instalado com sucesso!")
print("Versão:", tf.__version__)
print("GPUs detectadas:", tf.config.list_physical_devices('GPU'))
EOF

echo "==============================="
echo "🎯 Ambiente pronto!"
echo "Ative-o com:"
echo "source ~/tf212_env/bin/activate"
echo "E rode seu script com: python seu_script.py"
echo "==============================="
