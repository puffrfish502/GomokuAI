import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path

import tkinter as tk
from PIL import Image

from src.board import Board, compute_zobrist_hash, format_move
from src.gui import GomokuApp


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def capture_window(hwnd, path):
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT,
                                wintypes.UINT, wintypes.LPVOID,
                                ctypes.POINTER(BITMAPINFO), wintypes.UINT]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("GetWindowRect 失败")
    width, height = rect.right - rect.left, rect.bottom - rect.top
    window_dc = user32.GetWindowDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    old = gdi32.SelectObject(memory_dc, bitmap)
    try:
        if not user32.PrintWindow(hwnd, memory_dc, 2):
            raise RuntimeError("PrintWindow 失败")
        info = BITMAPINFO()
        info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        info.bmiHeader.biWidth = width
        info.bmiHeader.biHeight = -height
        info.bmiHeader.biPlanes = 1
        info.bmiHeader.biBitCount = 32
        buffer = ctypes.create_string_buffer(width * height * 4)
        if not gdi32.GetDIBits(memory_dc, bitmap, 0, height, buffer,
                               ctypes.byref(info), 0):
            raise RuntimeError("GetDIBits 失败")
        image = Image.frombuffer("RGB", (width, height), buffer, "raw", "BGRX", 0, 1)
        image.save(path)
    finally:
        gdi32.SelectObject(memory_dc, old)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)
        user32.ReleaseDC(hwnd, window_dc)


def run_case(root, app, name, difficulty, nn=False):
    moves = [(5, 7), (6, 7), (6, 6), (7, 5), (6, 8),
             (7, 10), (7, 7), (8, 6), (8, 8)]
    app.token += 1
    app.board = Board.from_moves(moves)
    app.busy = False
    app.hint_move = None
    app.difficulty.set(difficulty)
    app.on_difficulty_change()
    app.use_nn_prior.set(nn)
    app.use_nn_eval.set(nn)
    app.nn_model_path.set(str(Path("models/tiny_policy_value.npz").resolve()))
    app.search_info.set("")
    app.draw_board()
    root.update()
    app.start_worker("ai")
    if not app.busy:
        raise RuntimeError(f"{name} 后台线程未启动：{app.status.get()}")
    deadline = time.perf_counter() + 10
    while app.busy and time.perf_counter() < deadline:
        root.update()
        time.sleep(0.01)
    root.update()
    if app.busy:
        raise TimeoutError(f"{name} 超过 10 秒未完成")
    if app.status.get().startswith("计算失败"):
        raise RuntimeError(app.status.get())
    move = app.board.moves[-1]
    if app.board.zobrist_hash != compute_zobrist_hash(app.board):
        raise RuntimeError(f"{name} 增量哈希与全量重算不一致")
    if not nn and move not in {(5, 5), (9, 9)}:
        raise AssertionError(f"{name} 未防守原活三：{format_move(*move)}")
    screenshot = Path(f"docs/advanced_gui_{name}.png")
    root.update_idletasks()
    time.sleep(0.05)
    root.update()
    capture_window(root.winfo_id(), screenshot)
    return {
        "name": name, "difficulty": difficulty, "nn": nn,
        "move": format_move(*move), "detail": app.search_info.get(),
        "screenshot": str(screenshot), "plies": len(app.board.moves),
        "hash_verified": True,
    }


def main():
    root = tk.Tk()
    root.geometry("+40+40")
    app = GomokuApp(root)
    records = []
    try:
        root.update()
        records.append(run_case(root, app, "normal", "普通"))
        records.append(run_case(root, app, "hard", "困难"))
        records.append(run_case(root, app, "nn", "普通", nn=True))
    finally:
        app.close()
    text = ["真实 Tkinter 后台线程 + 主线程落子 + PrintWindow 离屏截图。"]
    for record in records:
        text.extend([f"{record['name']} 应手：{record['move']}",
                     f"搜索详情：{record['detail']}",
                     f"截图：{record['screenshot']}；哈希对账：通过"])
    Path("docs/advanced_gui_verification.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    Path("docs/advanced_gui_verification.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
