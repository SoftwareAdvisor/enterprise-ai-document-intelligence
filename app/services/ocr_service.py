"""
OCR Service - Handles text extraction from scanned documents/images.
Uses Tesseract OCR (optional dependency).
"""
import io
import logging

logger = logging.getLogger(__name__)


class OCRService:
    """OCR service for extracting text from images and scanned PDFs."""

    def __init__(self, enabled: bool = True, language: str = "eng",
                 tesseract_cmd: str = ""):
        self.enabled = enabled
        self.language = language
        self._pytesseract = None

        if not enabled:
            logger.info("OCR disabled by configuration")
            return

        try:
            import pytesseract
            from PIL import Image
            self._pytesseract = pytesseract
            self._Image = Image

            if tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

            # Test if tesseract is available
            try:
                pytesseract.get_tesseract_version()
                logger.info(f"OCR service initialized with Tesseract (lang={language})")
            except EnvironmentError:
                logger.warning(
                    "Tesseract binary not found. OCR will be skipped. "
                    "Install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki"
                )
                self.enabled = False

        except ImportError:
            logger.warning("pytesseract/Pillow not installed. OCR disabled.")
            self.enabled = False

    def extract_text_from_image(self, image_bytes: bytes) -> str:
        """Extract text from a single image (bytes)."""
        if not self.enabled or self._pytesseract is None:
            return ""

        try:
            image = self._Image.open(io.BytesIO(image_bytes))
            text = self._pytesseract.image_to_string(image, lang=self.language)
            return text.strip()
        except Exception as e:
            logger.error(f"OCR failed on image: {e}")
            return ""

    def extract_text_from_pdf_page(self, page_pixmap) -> str:
        """Extract text from a PyMuPDF page pixmap (scanned page)."""
        if not self.enabled or self._pytesseract is None:
            return ""

        try:
            # Convert pixmap to PIL Image
            img_data = page_pixmap.tobytes("png")
            image = self._Image.open(io.BytesIO(img_data))
            text = self._pytesseract.image_to_string(image, lang=self.language)
            return text.strip()
        except Exception as e:
            logger.error(f"OCR failed on PDF page: {e}")
            return ""

    def is_available(self) -> bool:
        """Check if OCR is available."""
        return self.enabled and self._pytesseract is not None
