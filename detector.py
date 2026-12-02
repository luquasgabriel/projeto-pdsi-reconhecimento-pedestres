from ultralytics import YOLO


class PersonDetector:
    """Encapsula o modelo YOLO usado para localizar pessoas no vídeo."""

    def __init__(self):
        # O arquivo de pesos fica na raiz do projeto para facilitar a execução
        # local e evitar uma nova busca pelo modelo a cada frame.
        self.model = YOLO("yolo26n.pt")

    def detect(self, frame):
        """Retorna as caixas das pessoas encontradas no frame."""
        # A classe 0 corresponde a pessoa no conjunto de classes do COCO.
        # Mantemos apenas detecções com confiança mínima de 40%.
        result = self.model.predict(
            frame,
            classes=[0],
            conf=0.4,
            imgsz=640,
            verbose=False
        )[0]

        return result.boxes.xyxy.cpu().numpy()
