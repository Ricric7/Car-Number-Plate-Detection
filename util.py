import string
import cv2
import numpy as np
import easyocr

reader = easyocr.Reader(['en'], gpu=False)

# Mapping dictionaries for character correction
dict_char_to_int = {
    'O': '0',
    'I': '1',
    'J': '3',
    'A': '4',
    'G': '6',
    'S': '5'
}

dict_int_to_char = {
    '0': 'O',
    '1': 'I',
    '3': 'J',
    '4': 'A',
    '6': 'G',
    '5': 'S'
}


def write_csv(results, output_path):
    """
    Write the results to a CSV file.

    Args:
        results (dict): Dictionary containing the results.
        output_path (str): Path to the output CSV file.
    """
    with open(output_path, 'w') as f:
        f.write('{},{},{},{},{},{},{}\n'.format(
            'frame_nmr', 'car_id', 'car_bbox',
            'license_plate_bbox', 'license_plate_bbox_score',
            'license_number', 'license_number_score'
        ))

        for frame_nmr in results.keys():
            for car_id in results[frame_nmr].keys():
                print(results[frame_nmr][car_id])
                if 'car' in results[frame_nmr][car_id].keys() and \
                   'license_plate' in results[frame_nmr][car_id].keys() and \
                   'text' in results[frame_nmr][car_id]['license_plate'].keys():
                    f.write('{},{},{},{},{},{},{}\n'.format(
                        frame_nmr,
                        car_id,
                        '[{} {} {} {}]'.format(
                            results[frame_nmr][car_id]['car']['bbox'][0],
                            results[frame_nmr][car_id]['car']['bbox'][1],
                            results[frame_nmr][car_id]['car']['bbox'][2],
                            results[frame_nmr][car_id]['car']['bbox'][3]),
                        '[{} {} {} {}]'.format(
                            results[frame_nmr][car_id]['license_plate']['bbox'][0],
                            results[frame_nmr][car_id]['license_plate']['bbox'][1],
                            results[frame_nmr][car_id]['license_plate']['bbox'][2],
                            results[frame_nmr][car_id]['license_plate']['bbox'][3]),
                        results[frame_nmr][car_id]['license_plate']['bbox_score'],
                        results[frame_nmr][car_id]['license_plate']['text'],
                        results[frame_nmr][car_id]['license_plate']['text_score']
                    ))
        f.close()


def license_complies_format(text):
    """Check if plate text has at least letters and digits (min length 5)."""
    if len(text) < 5:
        return False
    has_letter = any(c.isalpha() for c in text)
    has_digit  = any(c.isdigit() for c in text)
    return has_letter and has_digit


def smart_format(text):
    """
    Correct common OCR character confusions on number plates.
    Applies context-free substitution (no positional assumption).
    """
    corrected = ""
    for c in text:
        if c in ['O', 'Q']:
            corrected += '0'
        elif c in ['I', 'L']:
            corrected += '1'
        elif c == 'Z':
            corrected += '2'
        elif c == 'S':
            corrected += '5'
        elif c == 'B':
            corrected += '8'
        else:
            corrected += c
    return corrected


def preprocess_plate(plate_img):
    """
    Return multiple preprocessed versions of the plate crop so PaddleOCR
    can pick the clearest one.
    """
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

    # Upscale for better OCR accuracy
    scale = 2
    h, w = gray.shape
    gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    # CLAHE for contrast normalisation
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Binary thresh (dark text on light background)
    _, thresh_binary = cv2.threshold(enhanced, 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Inverted thresh (light text on dark background)
    thresh_inv = cv2.bitwise_not(thresh_binary)

    # Convert back to BGR so PaddleOCR accepts them
    variants = [
        cv2.cvtColor(enhanced,      cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(thresh_binary, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(thresh_inv,    cv2.COLOR_GRAY2BGR),
    ]
    return variants


def read_license_plate(license_plate_crop):

    if len(license_plate_crop.shape) == 2:
        license_plate_crop = cv2.cvtColor(
            license_plate_crop,
            cv2.COLOR_GRAY2BGR
        )

    variants = preprocess_plate(license_plate_crop)

    best_text = None
    best_score = 0

    for img_variant in variants:

        try:
            detections = reader.readtext(img_variant)
        except Exception:
            continue

        for detection in detections:

            text = detection[1]
            score = detection[2]

            text = text.upper().replace(' ', '')
            text = ''.join(c for c in text if c.isalnum())

            if len(text) < 5:
                continue

            text = smart_format(text)

            if license_complies_format(text) and score > best_score:
                best_text = text
                best_score = score

    return best_text, best_score


def get_car(license_plate, vehicle_track_ids):
    """
    Find which tracked vehicle bbox contains the given license plate bbox.
    Uses intersection-over-plate-area (IoP) instead of IoU so small plates
    inside large vehicle boxes still match correctly.

    Args:
        license_plate : (x1, y1, x2, y2)
        vehicle_track_ids : list of (xcar1, ycar1, xcar2, ycar2, car_id)

    Returns:
        (xcar1, ycar1, xcar2, ycar2, car_id) of best match, or (-1,...,-1)
    """
    x1, y1, x2, y2 = license_plate

    best_iou   = 0
    best_match = (-1, -1, -1, -1, -1)

    for xcar1, ycar1, xcar2, ycar2, car_id in vehicle_track_ids:
        xi1 = max(x1, xcar1)
        yi1 = max(y1, ycar1)
        xi2 = min(x2, xcar2)
        yi2 = min(y2, ycar2)

        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        plate_area = (x2 - x1) * (y2 - y1)

        iop = inter_area / plate_area if plate_area > 0 else 0

        if iop > best_iou:
            best_iou   = iop
            best_match = (xcar1, ycar1, xcar2, ycar2, car_id)

    if best_iou < 0.1:
        return -1, -1, -1, -1, -1

    return best_match