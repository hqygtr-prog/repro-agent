"""PDF 论文读取工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

try:
    import fitz
except ImportError as exc:
    raise ImportError(
        "PyMuPDF is required. Install it with: pip install pymupdf"
    ) from exc


class PDFReaderError(Exception):
    """PDF 读取相关基础异常。"""


class PDFPathNotFoundError(PDFReaderError):
    """PDF 路径不存在。"""


class PDFInvalidFormatError(PDFReaderError):
    """文件不是有效的 PDF 格式。"""


class PDFReadError(PDFReaderError):
    """PDF 打开或解析失败。"""


class PDFReader:
    """使用 PyMuPDF 读取本地 PDF 并提取文本。"""

    def __init__(self, pdf_path: str | Path) -> None:
        self.pdf_path = Path(pdf_path).expanduser()

    def validate_path(self) -> bool:
        """检查路径是否存在且为 PDF 文件。"""
        return self.pdf_path.is_file() and self.pdf_path.suffix.lower() == ".pdf"

    def _ensure_valid_path(self) -> None:
        """校验路径，不合法时抛出对应异常。"""
        if not self.pdf_path.exists():
            raise PDFPathNotFoundError(f"PDF file not found: {self.pdf_path}")
        if not self.pdf_path.is_file():
            raise PDFInvalidFormatError(f"Path is not a file: {self.pdf_path}")
        if self.pdf_path.suffix.lower() != ".pdf":
            raise PDFInvalidFormatError(
                f"Expected a .pdf file, got: {self.pdf_path.suffix or '(no extension)'}"
            )

    def _open_document(self) -> fitz.Document:
        """打开 PDF 文档。"""
        self._ensure_valid_path()
        try:
            document = fitz.open(str(self.pdf_path))
        except Exception as exc:
            raise PDFReadError(
                f"Failed to open PDF: {self.pdf_path}. Reason: {exc}"
            ) from exc

        if document.page_count == 0:
            document.close()
            raise PDFReadError(f"PDF has no pages: {self.pdf_path}")

        return document

    def extract_text(self, max_pages: Optional[int] = None) -> str:
        """
        从 PDF 提取纯文本。

        Args:
            max_pages: 最多读取页数，None 表示读取全部页面。

        Returns:
            提取出的文本字符串。
        """
        document = self._open_document()
        text_parts: list[str] = []

        try:
            page_count = document.page_count
            if max_pages is not None:
                if max_pages <= 0:
                    raise ValueError("max_pages must be a positive integer.")
                page_count = min(page_count, max_pages)

            for page_index in range(page_count):
                page = document.load_page(page_index)
                page_text = page.get_text("text").strip()
                if page_text:
                    text_parts.append(page_text)
        except PDFReaderError:
            raise
        except Exception as exc:
            raise PDFReadError(
                f"Failed to extract text from PDF: {self.pdf_path}. Reason: {exc}"
            ) from exc
        finally:
            document.close()

        return "\n\n".join(text_parts).strip()

    def extract_first_pages(self, n: int = 5) -> str:
        """
        仅读取前几页文本，用于快速分析。

        Args:
            n: 读取页数，默认 5 页。

        Returns:
            前几页拼接后的文本字符串。
        """
        if n <= 0:
            raise ValueError("n must be a positive integer.")
        return self.extract_text(max_pages=n)

    def save_raw_text(self, output_path: str | Path) -> Path:
        """
        提取全文并保存到本地文本文件。

        Args:
            output_path: 输出文件路径。

        Returns:
            写入后的文件路径。
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        text = self.extract_text()
        output.write_text(text, encoding="utf-8")
        return output
