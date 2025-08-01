import cv2

# Carregar classificadores Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
mouth_cascade = cv2.CascadeClassifier('haarcascade_mcs_mouth.xml')

# Captura de vídeo da webcam
camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()
    if not ret:
        break

    # Converter para escala de cinza
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectar rostos
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        # Desenhar retângulo no rosto
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)

        # Região de interesse (ROI) dentro do rosto
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detectar olhos dentro do rosto
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 255), 2)

        # Detectar boca (normalmente na parte inferior do rosto)
        mouth = mouth_cascade.detectMultiScale(roi_gray, scaleFactor=1.5, minNeighbors=11, minSize=(30, 30))
        for (mx, my, mw, mh) in mouth:
            if my > h/2:  # filtrar bocas que aparecem na parte inferior do rosto
                cv2.rectangle(roi_color, (mx, my), (mx+mw, my+mh), (0, 0, 255), 2)
                break  # desenha uma boca por rosto

    # Mostrar frame com detecções
    cv2.imshow('Detecção de Rosto, Olhos e Boca', frame)

    # Tecla "q" para sair
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Encerrar
camera.release()
cv2.destroyAllWindows()
