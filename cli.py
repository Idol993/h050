import logging
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from config import (
    DEFAULT_DPI,
    DEFAULT_LANG,
    DEFAULT_THREADS,
    ERROR_LOG_FILE,
    LOW_CONFIDENCE_THRESHOLD,
    SUPPORTED_LANGS,
)
from ocr_engine import get_ocr_engine
from preprocessor import pdf_to_images, preprocess_image
from structurer import build_page_result, save_json_output, save_text_output

console = Console()


def setup_error_log(output_dir: str) -> str:
    log_path = os.path.join(output_dir, ERROR_LOG_FILE)
    logger = logging.getLogger("pdf_ocr_errors")
    logger.setLevel(logging.ERROR)

    if logger.handlers:
        logger.handlers.clear()

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.ERROR)
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return log_path


def log_error(pdf_name: str, error_msg: str) -> None:
    logger = logging.getLogger("pdf_ocr_errors")
    logger.error(f"[{pdf_name}] {error_msg}")
    logger.error(traceback.format_exc())


def find_pdfs(input_dir: str) -> list:
    pdf_path = Path(input_dir)
    return sorted(pdf_path.glob("**/*.pdf"))


def is_processed(pdf_file: Path, output_dir: str) -> bool:
    json_name = pdf_file.stem + ".json"
    json_path = os.path.join(output_dir, json_name)
    return os.path.exists(json_path)


def process_single_page(args):
    page_num, image, lang = args
    try:
        preprocessed = preprocess_image(image)
        ocr_engine = get_ocr_engine(lang)
        text_blocks = ocr_engine.recognize(preprocessed)
        page_result = build_page_result(page_num, text_blocks)
        del preprocessed
        return page_result, None
    except Exception as e:
        return None, (page_num, str(e))


def process_pdf(
    pdf_path: str,
    output_dir: str,
    lang: str = DEFAULT_LANG,
    dpi: int = DEFAULT_DPI,
    page_range: str = None,
) -> dict:
    pdf_file = Path(pdf_path)
    pdf_name = pdf_file.name

    if is_processed(pdf_file, output_dir):
        return {"status": "skipped", "pdf": pdf_name}

    try:
        pages = pdf_to_images(str(pdf_path), dpi=dpi, page_range=page_range)
    except Exception as e:
        log_error(pdf_name, f"PDF 转换失败: {e}")
        return {"status": "failed", "pdf": pdf_name, "error": str(e)}

    all_results = []
    errors = []

    page_args = [(page_num, img, lang) for page_num, img in pages]

    with ThreadPoolExecutor(max_workers=DEFAULT_THREADS) as executor:
        futures = {
            executor.submit(process_single_page, arg): arg[0]
            for arg in page_args
        }
        for future in as_completed(futures):
            page_num = futures[future]
            try:
                result, err = future.result()
                if err:
                    errors.append(err)
                else:
                    all_results.append(result)
            except Exception as e:
                errors.append((page_num, str(e)))

    for _, img in pages:
        del img
    del pages

    all_results.sort(key=lambda x: x["page"])

    base_name = pdf_file.stem
    json_path = os.path.join(output_dir, f"{base_name}.json")
    txt_path = os.path.join(output_dir, f"{base_name}.txt")

    save_json_output(all_results, json_path)
    save_text_output(all_results, txt_path)

    status = "success" if not errors else "partial"
    return {
        "status": status,
        "pdf": pdf_name,
        "pages_processed": len(all_results),
        "errors": errors,
    }


def scan_pdf_directory(input_dir: str, output_dir: str) -> tuple:
    pdfs = find_pdfs(input_dir)
    total = len(pdfs)
    processed = sum(1 for p in pdfs if is_processed(p, output_dir))
    remaining = total - processed
    return pdfs, total, processed, remaining


@click.group()
def cli():
    """PDF 批量 OCR 命令行工具 - 扫描件文字识别与结构化提取"""
    pass


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--output", "-o", required=True, type=click.Path(file_okay=False), help="输出目录")
@click.option("--lang", "-l", default=DEFAULT_LANG, type=click.Choice(SUPPORTED_LANGS), help="识别语言")
@click.option("--dpi", default=DEFAULT_DPI, type=int, help="PDF 转图片 DPI")
@click.option("--threads", "-t", default=DEFAULT_THREADS, type=int, help="并行线程数")
@click.option("--pages", default=None, help="页码范围，如 1-10,15,20-30")
@click.option("--no-skip", is_flag=True, help="不跳过已处理文件，强制重新处理")
def ocr(input_dir, output, lang, dpi, threads, pages, no_skip):
    """批量对目录下的 PDF 进行 OCR 识别"""
    global DEFAULT_THREADS
    DEFAULT_THREADS = threads

    os.makedirs(output, exist_ok=True)
    log_path = setup_error_log(output)

    pdfs, total, processed_count, remaining = scan_pdf_directory(input_dir, output)

    if no_skip:
        remaining = total

    console.print(f"[bold cyan]PDF 批量 OCR 工具[/bold cyan]")
    console.print(f"输入目录: {input_dir}")
    console.print(f"输出目录: {output}")
    console.print(f"识别语言: {lang}")
    console.print(f"DPI: {dpi}")
    console.print(f"线程数: {threads}")
    console.print(f"总共 PDF: {total} 个，已处理: {processed_count} 个，待处理: {remaining} 个")
    console.print()

    if total == 0:
        console.print("[yellow]未找到 PDF 文件[/yellow]")
        return

    if no_skip:
        pdfs_to_process = pdfs
    else:
        pdfs_to_process = [p for p in pdfs if not is_processed(p, output)]

    results = []

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("处理中", total=len(pdfs_to_process))

        for pdf_path in pdfs_to_process:
            progress.update(task, description=f"处理: {pdf_path.name}")
            try:
                result = process_pdf(
                    str(pdf_path),
                    output,
                    lang=lang,
                    dpi=dpi,
                    page_range=pages,
                )
                results.append(result)
            except Exception as e:
                log_error(pdf_path.name, f"处理失败: {e}")
                results.append({
                    "status": "failed",
                    "pdf": pdf_path.name,
                    "error": str(e),
                })
            progress.advance(task)

    success = sum(1 for r in results if r["status"] == "success")
    partial = sum(1 for r in results if r["status"] == "partial")
    failed = sum(1 for r in results if r["status"] == "failed")
    skipped = sum(1 for r in results if r["status"] == "skipped")

    console.print()
    console.print("[bold green]处理完成[/bold green]")

    table = Table(title="处理结果统计")
    table.add_column("状态", style="cyan")
    table.add_column("数量", justify="right")
    table.add_row("成功", str(success), style="green")
    table.add_row("部分成功", str(partial), style="yellow")
    table.add_row("失败", str(failed), style="red")
    if not no_skip:
        table.add_row("跳过", str(skipped), style="dim")
    console.print(table)

    if failed > 0 or partial > 0:
        console.print(f"\n[yellow]错误日志已保存到: {log_path}[/yellow]")


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--output", "-o", required=True, type=click.Path(dir_okay=False), help="输出合并后的 JSON 文件")
def merge(input_dir, output):
    """将目录下的所有 JSON 结果合并为单个文件"""
    from structurer import merge_json_files

    console.print(f"[bold cyan]合并 JSON 结果[/bold cyan]")
    console.print(f"输入目录: {input_dir}")
    console.print(f"输出文件: {output}")

    try:
        merge_json_files(input_dir, output)
        console.print("[bold green]合并完成[/bold green]")
    except Exception as e:
        console.print(f"[bold red]合并失败: {e}[/bold red]")
        raise click.Abort()


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
def status(input_dir):
    """查看目录下 PDF 的处理状态"""
    output_dir = input_dir
    pdfs, total, processed, remaining = scan_pdf_directory(input_dir, output_dir)

    table = Table(title="PDF 处理状态")
    table.add_column("文件名", style="cyan")
    table.add_column("状态", justify="center")

    for pdf in pdfs:
        done = is_processed(pdf, output_dir)
        status_text = "[green]已处理[/green]" if done else "[yellow]未处理[/yellow]"
        table.add_row(pdf.name, status_text)

    console.print(table)
    console.print(f"\n总计: {total} 个，已处理: {processed} 个，待处理: {remaining} 个")


if __name__ == "__main__":
    cli()
