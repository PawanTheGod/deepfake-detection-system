import cv2
from retinaface import RetinaFace


def detect_faces(image, mode="image"):
    """
    RetinaFace-based face detector (RESEARCH-GRADE)

    Args:
        image (np.ndarray): BGR image
        mode (str): "image" or "video"

    Returns:
        faces (list of dict):
            {
                "crop": face_img,
                "confidence": float,
                "bbox": (x1, y1, x2, y2)
            }
        status (str):
            PASS
            FAIL_NO_FACE
            FAIL_MULTIPLE_FACES
    """

    if image is None:
        return [], "FAIL_NO_FACE"

    detections = RetinaFace.detect_faces(image)

    if detections is None or len(detections) == 0:
        return [], "FAIL_NO_FACE"

    h, w = image.shape[:2]
    faces = []

    for _, det in detections.items():
        x1, y1, x2, y2 = det["facial_area"]
        confidence = float(det["score"])

        # Clamp bounding box
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        face_crop = image[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        faces.append({
            "crop": face_crop,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2)
        })

    # ---------- IMAGE MODE RULES ----------
    if mode == "image":
        if len(faces) == 0:
            return [], "FAIL_NO_FACE"
        if len(faces) > 1:
            return [], "FAIL_MULTIPLE_FACES"

    # ---------- VIDEO MODE RULES ----------
    if len(faces) == 0:
        return [], "FAIL_NO_FACE"

    return faces, "PASS"
