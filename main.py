from flask import Flask, request, jsonify
from keras.models import load_model
import pickle
import numpy as np
import cv2
import os
import uuid

from helpers import resize_to_fit
from tratarcaptcha import tratar_imagens
from imutils import paths

# Inicializar Flask
app = Flask(__name__)

# Carregar modelo e rótulos uma vez
modelo = load_model("modelo_treinadoV2.hdf5")
with open("rotulos_modelo.dat", "rb") as arquivo_tradutor:
    lb = pickle.load(arquivo_tradutor)

# Parâmetros constantes
MIN_AREA = 90       # menor para não descartar caracteres finos
MIN_ALTURA = 10      # menor altura mínima
MARGEM = 2
KERNEL_SIZE = (2, 2)
LARGURA_MIN_CHAR = 20
LARGURA_MAX_CHAR = 70

def inverter_cores(imagem):
    return cv2.bitwise_not(imagem)

def separar_caracteres_largos(roi):
    altura, largura = roi.shape
    mid_point = largura // 2
    segmentos = []
    roi1 = roi[:, :mid_point]
    roi2 = roi[:, mid_point:]

    for roi_part in [roi1, roi2]:
        coords = np.where(roi_part > 0)
        if len(coords[0]) > 0:
            y_min, y_max = np.min(coords[0]), np.max(coords[0])
            x_min, x_max = np.min(coords[1]), np.max(coords[1])
            w_seg = x_max - x_min + 1
            h_seg = y_max - y_min + 1

            if LARGURA_MIN_CHAR <= w_seg <= LARGURA_MAX_CHAR and h_seg >= MIN_ALTURA // 4:
                char_img = roi_part[y_min:y_max+1, x_min:x_max+1]
                segmentos.append(char_img)

    return segmentos if len(segmentos) > 0 else [roi]

def processar_imagem(img):
    # Converter para escala de cinza
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Melhorar contraste com CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Threshold adaptativo
    bin_img = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # Dilatar levemente
    kernel = np.ones(KERNEL_SIZE, np.uint8)
    bin_img = cv2.dilate(bin_img, kernel, iterations=1)

    # Fechar pequenos buracos
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Encontrar contornos
    contornos, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    caracteres = []
    for cnt in contornos:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or h < MIN_ALTURA:
            continue
        roi = bin_img[y:y+h, x:x+w]
        densidade = cv2.countNonZero(roi) / (w * h)
        if densidade < 0.03:
            continue

        if w > LARGURA_MAX_CHAR:
            segmentos = separar_caracteres_largos(roi)
            for i, segmento in enumerate(segmentos):
                char_img = inverter_cores(segmento)
                caracteres.append({'img': char_img, 'pos': (x + i * w//len(segmentos), y, segmento.shape[1], segmento.shape[0])})
        else:
            roi = inverter_cores(roi)
            caracteres.append({'img': roi, 'pos': (x, y, w, h)})

    # Ordenar da esquerda para direita
    caracteres.sort(key=lambda c: c['pos'][0])
    caracteres_finais = []

    for i, char in enumerate(caracteres):
        x1, y1, w1, h1 = char['pos']
        sobrepoe = False
        for added in caracteres_finais:
            x2, y2, w2, h2 = added['pos']
            x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            overlap_ratio = x_overlap / min(w1, w2) if min(w1, w2) > 0 else 0
            if overlap_ratio > 0.5:
                sobrepoe = True
                break
        if not sobrepoe:
            caracteres_finais.append(char)

    # --- NOVO: salvar cada caractere segmentado para debug ---
    # debug_folder = "debug_chars"
    # if not os.path.exists(debug_folder):
    #     os.makedirs(debug_folder)
    # for i, char in enumerate(caracteres_finais):
    #     cv2.imwrite(f"{debug_folder}/{uuid.uuid4().hex}_{i}.png", char['img'])
    # ---------------------------------------------------------

    return caracteres_finais

@app.route("/resolver_captcha", methods=["POST"])
def resolver_captcha():
    if 'imagem' not in request.files:
        return jsonify({"erro": "Nenhuma imagem enviada."}), 400

    imagem_file = request.files['imagem']

    # Caminho do arquivo temporário
    nome_temp = f"resolver/{uuid.uuid4().hex}.png"
    imagem_file.save(nome_temp)

    # # Salvar cópia da imagem recebida
    # if not os.path.exists("recebidas"):
    #     os.makedirs("recebidas")
    # nome_salvo = f"recebidas/{uuid.uuid4().hex}.png"
    # cv2.imwrite(nome_salvo, cv2.imread(nome_temp))

    try:
        tratar_imagens("resolver", "resolver")
        imagem = cv2.imread(nome_temp)
        caracteres = processar_imagem(imagem)

        if not caracteres:
            return jsonify({"erro": "Nenhum caractere identificado."}), 422

        previsao = []
        for char in caracteres:
            img_letra = resize_to_fit(char['img'], 20, 20)
            img_letra = np.expand_dims(img_letra, axis=2)
            img_letra = np.expand_dims(img_letra, axis=0)

            letra_prevista = modelo.predict(img_letra, verbose=0)
            letra_prevista = lb.inverse_transform(letra_prevista)[0]
            previsao.append(letra_prevista)

        texto = "".join(previsao)
      
        print("texto:", texto)
        return jsonify({"resultado": texto})

    except Exception as e:
        return jsonify({"erro": str(e)}), 500
    finally:
        if os.path.exists(nome_temp):
            os.remove(nome_temp)

if __name__ == "__main__":
    if not os.path.exists("resolver"):
        os.makedirs("resolver")
    app.run(host="0.0.0.0", port=5000, debug=True)
