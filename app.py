from flask import Flask, request, jsonify
import dlib
import numpy as np
import os
import cv2
import base64 # Para decodificar a imagem

# --- Configuração Inicial (Carrega os modelos) ---
print("Carregando modelos do dlib...")

# Define o caminho absoluto para a pasta 'models'
# Isso garante que funcione, não importa de onde você rode o script
APP_ROOT = os.path.dirname(os.path.abspath(__file__)) # Caminho da pasta do app.py
MODELS_DIR = os.path.join(APP_ROOT, 'models')        # Caminho da pasta models

PREDICTOR_PATH = os.path.join(MODELS_DIR, "shape_predictor_5_face_landmarks.dat")
RECOG_PATH = os.path.join(MODELS_DIR, "dlib_face_recognition_resnet_model_v1.dat")

detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor(PREDICTOR_PATH)
rec = dlib.face_recognition_model_v1(RECOG_PATH)
print("Modelos carregados.")

# --- Nosso "Banco de Dados" Falso ---
# Vamos salvar o VETOR (lista) associado ao nome
db_usuarios = {}

# Cria a nossa aplicação Flask
app = Flask(__name__)

# --- Função Auxiliar para decodificar a imagem ---
def base64_para_imagem(string_base64):
    try:
        # A string pode vir com um cabeçalho "data:image/jpeg;base64,"
        # Precisamos remover isso antes de decodificar
        if "," in string_base64:
            cabecalho, dados_img = string_base64.split(',', 1)
        else:
            dados_img = string_base64
            
        # Decodifica a string Base64 para bytes
        bytes_decodificados = base64.b64decode(dados_img)
        
        # Converte os bytes para um array numpy
        array_np = np.frombuffer(bytes_decodificados, np.uint8)
        
        # Decodifica o array numpy para uma imagem OpenCV (em formato BGR)
        img = cv2.imdecode(array_np, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"Erro ao decodificar imagem: {e}")
        return None

# --- Função Auxiliar para extrair o vetor ---
def extrair_vetor_facial(img):
    try:
        # Converte a imagem para RGB (dlib usa RGB)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detecta rostos
        rects = detector(rgb, 1)
        
        # Se não achou NENHUM rosto, ou achou MAIS DE UM
        if len(rects) != 1:
            print(f"Erro: Encontrados {len(rects)} rostos. Esperado 1.")
            return None

        # Extrai os landmarks e calcula o vetor
        shape = sp(rgb, rects[0])
        chip = dlib.get_face_chip(rgb, shape)
        vec = rec.compute_face_descriptor(chip)
        
        # Retorna o vetor como uma lista Python
        return np.array(vec, dtype=np.float32).tolist()
        
    except Exception as e:
        print(f"Erro ao extrair vetor: {e}")
        return None

# --- ENDPOINT DE CADASTRO ---
@app.route('/api/cadastrar', methods=['POST'])
def cadastrar_usuario():
    print("\n--- Recebida requisição em /api/cadastrar ---")
    dados = request.get_json()

    # 1. Validação básica
    if not dados or 'nome_usuario' not in dados or 'imagem_base64' not in dados:
        return jsonify({'erro': 'Dados incompletos. Faltando nome_usuario ou imagem_base64'}), 400

    nome = dados['nome_usuario']
    img_b64 = dados['imagem_base64']

    if nome in db_usuarios:
        return jsonify({'erro': f'Usuario {nome} ja existe.'}), 409

    # 2. Processa a imagem Base64
    print(f"Processando imagem para: {nome}")
    imagem = base64_para_imagem(img_b64)
    if imagem is None:
        return jsonify({'erro': 'Formato de imagem Base64 invalido.'}), 400

    # 3. Extrai o vetor facial
    vetor_facial = extrair_vetor_facial(imagem)
    if vetor_facial is None:
        return jsonify({'erro': 'Nao foi possivel detectar um (e apenas um) rosto na imagem.'}), 400

    # 4. Salva no nosso "banco"
    db_usuarios[nome] = vetor_facial
    
    print(f"Sucesso! Usuario {nome} cadastrado.")
    print(f"Vetor (primeiros 5): {vetor_facial[:5]}...")
    print(f"Total de usuários no DB: {len(db_usuarios)}")
    
    return jsonify({
        'status': 'sucesso',
        'mensagem': f'Usuario {nome} cadastrado com sucesso.'
    }), 201


if __name__ == '__main__':
    # host='0.0.0.0' permite que a API seja acessada de fora do localhost
    # (útil para quando você subir para o servidor)
    app.run(host='0.0.0.0', port=5000, debug=True)