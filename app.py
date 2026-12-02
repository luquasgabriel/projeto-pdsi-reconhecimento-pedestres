
import time

import cv2
import numpy as np
import streamlit as st

from detector import PersonDetector

st.set_page_config(
    page_title="Monitoramento de pedestres",
    layout="wide"
)

st.title("Monitoramento de pedestres")

VIDEO_PATH = "video.mp4"

# Medidas da faixa, em metros, usadas para montar a vista de cima.
# A escala define quantos pixels representam cada metro na imagem corrigida.
WIDTH_M = 5.30
HEIGHT_M = 7.00
SCALE = 100

WIDTH = int(WIDTH_M * SCALE)
HEIGHT = int(HEIGHT_M * SCALE)

# A reprodução fica limitada para não sobrecarregar a interface.
DISPLAY_HEIGHT = 450
TARGET_FPS = 20

# Pontos relativos à imagem original que delimitam a faixa.
SOURCE = np.float32([
    [0.50, 0.43],
    [0.90, 0.47],
    [0.97, 0.74],
    [0.26, 0.63]
])

DESTINATION = np.float32([
    [0, 0],
    [WIDTH - 1, 0],
    [WIDTH - 1, HEIGHT - 1],
    [0, HEIGHT - 1]
])


@st.cache_resource
def load_detector():
    return PersonDetector()


def resize_height(image, height):
    """Redimensiona a imagem mantendo a proporção original."""
    h, w = image.shape[:2]
    width = int(w * height / h)

    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )


def add_title(image, title):
    """Escreve uma identificação no canto superior da imagem."""
    cv2.putText(
        image,
        title,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return image


def transform_point(x, y, matrix):
    """Converte um ponto da imagem original para a vista corrigida."""
    point = np.float32([[[x, y]]])

    transformed = cv2.perspectiveTransform(
        point,
        matrix
    )

    return transformed[0][0]


detector = load_detector()

# O vídeo é reaberto a cada execução do script, como é comum no Streamlit.
# O detector, por outro lado, fica em cache para não recarregar o modelo a cada
# atualização da página.
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    st.error("Não foi possível abrir o vídeo.")
    st.stop()

fps = cap.get(cv2.CAP_PROP_FPS)

if not np.isfinite(fps) or fps <= 0:
    # Alguns vídeos não informam o FPS corretamente. Nesse caso, usamos um
    # valor razoável para que o controle de reprodução continue funcionando.
    fps = 30

interval = 1 / min(fps, TARGET_FPS)

success, frame = cap.read()

if not success:
    cap.release()
    st.error("Não foi possível ler o vídeo.")
    st.stop()

# A matriz depende apenas do tamanho do vídeo, então basta calculá-la uma vez.
# SOURCE usa coordenadas proporcionais; multiplicamos por largura e altura
# para obter as coordenadas reais do primeiro frame.
h, w = frame.shape[:2]

source = SOURCE * np.float32([w, h])

matrix = cv2.getPerspectiveTransform(
    source,
    DESTINATION
)

placeholder = st.empty()

start_time = time.perf_counter()
frame_index = 0

try:
    while success:
        # Corrige a perspectiva para que a faixa seja exibida de cima.
        corrected = cv2.warpPerspective(
            frame,
            matrix,
            (WIDTH, HEIGHT)
        )

        original = frame.copy()

        boxes = detector.detect(frame)

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                original,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # O ponto usado na projeção é o centro da base da caixa.
            # A base costuma representar melhor a posição da pessoa no chão
            # do que o centro ou o topo da caixa delimitadora.
            foot_x = (x1 + x2) // 2
            foot_y = y2

            cv2.circle(
                original,
                (foot_x, foot_y),
                5,
                (0, 255, 255),
                -1
            )

            bev_x, bev_y = transform_point(
                foot_x,
                foot_y,
                matrix
            )

            if 0 <= bev_x < WIDTH and 0 <= bev_y < HEIGHT:

                cv2.circle(
                    corrected,
                    (int(bev_x), int(bev_y)),
                    7,
                    (0, 255, 255),
                    -1
                )

        original_display = resize_height(
            original,
            DISPLAY_HEIGHT
        )

        corrected_display = resize_height(
            corrected,
            DISPLAY_HEIGHT
        )

        add_title(
            original_display,
            f"Original | Pessoas: {len(boxes)}"
        )

        add_title(
            corrected_display,
            "Corrigida"
        )

        separator = np.full(
            (DISPLAY_HEIGHT, 12, 3),
            30,
            dtype=np.uint8
        )

        combined = np.hstack([
            original_display,
            separator,
            corrected_display
        ])

        # As duas imagens são enviadas juntas para evitar duas atualizações
        # separadas da interface a cada frame.
        placeholder.image(
            combined,
            channels="BGR",
            output_format="JPEG",
            use_container_width=True
        )

        elapsed = time.perf_counter() - start_time

        next_time = max(
            elapsed,
            frame_index / fps + interval
        )

        next_frame = max(
            frame_index + 1,
            int(next_time * fps)
        )

        # Se o processamento atrasar, pula frames para acompanhar o vídeo.
        # Isso evita que a aplicação acumule atraso progressivamente.
        for _ in range(next_frame - frame_index - 1):
            if not cap.grab():
                break

        frame_index = next_frame

        delay = frame_index / fps - (
            time.perf_counter() - start_time
        )

        if delay > 0:
            time.sleep(delay)

        success, frame = cap.read()

finally:
    cap.release()
