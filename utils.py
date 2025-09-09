# utils.py
import io
from PIL import Image

def read_imagefile(file) -> io.BytesIO:
    image_bytes = file.read()
    return io.BytesIO(image_bytes)
