# coding: utf-8
"""
CoTracker3 によるリアルタイムの点追跡（PyTorch が必要: pip install -r requirements-cotracker.txt）

    python cotracker_demo.py              # カメラ 0
    python cotracker_demo.py 1            # カメラ 1
    python cotracker_demo.py movie.mp4    # 動画ファイル

    おもなオプション:
      --grid 10       追跡点の格子の細かさ（約 10x10 点。多いほど細かく変形できるが遅い）
      --height 0      処理する画像の高さ（0 なら GPU は 384、CPU は 256。小さいほど速い）
      --device auto   auto / cuda / mps / cpu

キー操作（画像ウィンドウを選択した状態で）:
  1. 追跡したい範囲をマウスでドラッグして四角で囲む（囲まなければ画面全体）。
  2. Enter / SPACE で、範囲の中に追跡点を格子状に置いて追跡を始める。
     以後、カメラの映像を取り込み続けながら追跡結果を表示する。
  r : リセット（範囲の指定からやり直す）
  t : 軌跡の表示切り替え
  m : 格子（メッシュ）の表示切り替え
  q / ESC : 終了

CoTracker3（Meta, 2024）は、多数の点を同時に追跡するニューラルネットです。
点どうしの関係（同じ物体の点は一緒に動く）も使うので、隠れて見えなくなった点の位置も推定します。
ここではオンライン版を使い、映像を 8 コマずつまとめて（直前の 8 コマと合わせた 16 コマで）計算します。
そのため表示は実際より少し遅れます（右上が今のカメラ映像）。計算が追いつかないときはコマを間引きます。

右下には、追跡点が最初のコマの位置に戻るように範囲の画像を変形したもの（モーフィング）を表示します。
格子のマス目ごとに、4 隅の追跡点の動きを双線形補間して範囲の全画素を動かします（メッシュワープ）。
追跡がうまくいっていれば、物体が動いても右下の画像はほとんど動かず、明るさや表情などの変化だけが見えます。

モデル（約 100 MB）は初回の実行時にインターネットから自動でダウンロードされます。
GPU（NVIDIA の CUDA、Apple シリコンの Mac では MPS）があれば使い、なければ CPU で計算します。
"""

import argparse
import collections
import functools
import os
import sys
import threading
import time

import cv2
import numpy as np

try:
    import torch
except ImportError:
    sys.exit("PyTorch が入っていません。次のコマンドでインストールしてください:\n"
             "    pip install -r requirements-cotracker.txt")

WIN = "CoTracker3"
TRAIL = 15          # 軌跡として描く過去のコマ数

# CoTracker のプログラムは GitHub の公式リポジトリから torch.hub で取得する。
# main ブランチは更新されることがあるので、動作を確認したコミットに固定している
# （2025-01-21 の版。学習済みモデルはこの版のプログラムが Hugging Face の公式リポジトリから取得する）。
COTRACKER_REPO = "facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d"


# ---------------------------------------------------------------- デバイスとモデル

def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        if mps_supported():
            return "mps"
        print("この PyTorch (%s) は CoTracker に必要な演算を MPS で計算できないので CPU を使います。"
              "\n（pip install -U torch で新しくすると MPS で速く計算できます）" % torch.__version__)
    return "cpu"


def mps_supported():
    """CoTracker が使う 3 次元の grid_sample を MPS で計算できるか試す（古い PyTorch は未対応）。"""
    try:
        x = torch.zeros(1, 1, 2, 2, 2, device="mps")
        g = torch.zeros(1, 1, 1, 1, 3, device="mps")
        torch.nn.functional.grid_sample(x, g, align_corners=True)
        return True
    except Exception:
        return False


def load_model(device, size):
    """オンライン版の CoTracker3 を読み込み、試しに 1 回計算する。失敗したら CPU に切り替える。"""
    print("モデルを読み込んでいます（初回はダウンロードに時間がかかります）...")
    model = torch.hub.load(COTRACKER_REPO, "cotracker3_online", trust_repo=True, verbose=False)
    w, h = size
    model.interp_shape = (h, w)         # ネットワークに入れる画像の大きさ（標準は 384x512）
    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        try:
            model = model.to(dev)
            video = torch.zeros(1, model.step * 2, 3, h, w, device=dev)
            queries = torch.tensor([[[0.0, w / 2, h / 2]]], device=dev)
            t = time.time()
            with torch.no_grad():
                model(video_chunk=video, is_first_step=True, queries=queries)
                model(video_chunk=video)
            print("準備完了: デバイス %s（試しの計算 %.1f 秒）" % (dev, time.time() - t))
            return model, dev
        except (RuntimeError, NotImplementedError) as e:
            print("%s では計算できませんでした（%s）" % (dev, str(e).splitlines()[0]))
    sys.exit("CoTracker を動かせませんでした。")


# ---------------------------------------------------------------- 追跡（別スレッド）

class Tracker(threading.Thread):
    """映像を受け取り、step コマたまるごとに CoTracker で計算して結果を results に入れる。

    計算中に届いたコマが step より多ければ、等間隔に間引いて step コマにする。
    """

    def __init__(self, model, device, first, t0, points):
        super().__init__(daemon=True)
        self.model, self.device, self.step = model, device, model.step
        self.window = [first]                       # 直近の 2*step コマ
        self.stamps = [t0]                          # 各コマの撮影時刻
        self.queries = torch.tensor([[0.0, x, y] for x, y in points], device=device)[None]
        self.pending = []                           # まだ計算していない (画像, 時刻)
        self.results = collections.deque()          # (画像, 時刻, 点の位置, 見えているか)
        self.lock = threading.Lock()
        self.stop = False
        self.error = None
        self.track_fps = 0.0

    def add(self, img, t):
        with self.lock:
            self.pending.append((img, t))
            if len(self.pending) > 200:             # 計算が止まっていても溜めすぎない
                del self.pending[:100]

    def to_tensor(self, frames):
        video = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames])
        return torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(self.device)

    def run(self):
        try:
            with torch.no_grad():
                self.model(video_chunk=self.to_tensor(self.window), is_first_step=True, queries=self.queries)
            need = 2 * self.step - 1                # 最初は 1 コマ目と合わせて 16 コマで計算する
            done = 0                                # 結果を出したコマ数
            while not self.stop:
                with self.lock:
                    batch = None
                    if len(self.pending) >= need:
                        idx = np.linspace(0, len(self.pending) - 1, need).round().astype(int)
                        batch = [self.pending[i] for i in idx]
                        self.pending = []
                if batch is None:
                    time.sleep(0.005)
                    continue
                self.window = (self.window + [f for f, _ in batch])[-2 * self.step:]
                self.stamps = (self.stamps + [t for _, t in batch])[-2 * self.step:]
                t = time.time()
                with torch.no_grad():
                    tracks, vis = self.model(video_chunk=self.to_tensor(self.window))
                if self.stop:
                    break
                self.track_fps = self.step / (time.time() - t)
                tracks = tracks[0, done:].cpu().numpy()     # 今回新しく求まったコマの分
                vis = vis[0, done:].cpu().numpy()
                n = len(tracks)
                for f, ts, p, v in zip(self.window[-n:], self.stamps[-n:], tracks, vis):
                    self.results.append((f, ts, p, v))
                done += n
                need = self.step
        except Exception as e:                      # 表示側でメッセージを出す
            self.error = "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else "")


# ---------------------------------------------------------------- 追跡点と、最初のコマの形に戻す変形

def grid_points(rect, size, n):
    """範囲の縁から縁まで、等間隔の格子状に約 n x n 個の追跡点を置く。"""
    w, h = size
    x0, y0, x1, y1 = rect if rect else (0, 0, w, h)
    kx = max(2, round(n * np.sqrt((x1 - x0) / (y1 - y0))))     # 範囲の縦横比に合わせる
    ky = max(2, round(n * n / kx))
    xs = np.linspace(x0, x1 - 1, kx)
    ys = np.linspace(y0, y1 - 1, ky)
    return [(float(x), float(y)) for y in ys for x in xs], (x0, y0, x1, y1), (kx, ky)


def interp_matrix(n, k):
    """長さ n 画素の各画素について、等間隔に並んだ k 個の格子点の重み（線形補間）を並べた行列 (n, k)。"""
    u = np.arange(n) * (k - 1) / max(n - 1, 1)
    j = np.minimum(u.astype(int), k - 2)
    f = (u - j).astype(np.float32)
    m = np.zeros((n, k), np.float32)
    m[np.arange(n), j] = 1 - f
    m[np.arange(n), j + 1] = f
    return m


class Morph:
    """格子状の追跡点で範囲を四角形のマス目に分け、各画素の行き先をマス目の 4 隅の今の位置から
    双線形補間で求めて、追跡点が最初のコマの位置に戻るように範囲の画像を変形する（メッシュワープ）。

    最初のコマでの画素 (x, y) の今の位置 = 4 隅の今の位置を、(x, y) からの近さで重み付けして平均したもの。
    重みは x 方向と y 方向の線形補間の積なので、行列の掛け算 Wy @ G @ Wx^T で全画素を一度に計算できる。
    """

    def __init__(self, rect, grid):
        x0, y0, x1, y1 = rect
        self.kx, self.ky = grid
        self.wx = interp_matrix(x1 - x0, self.kx)                 # (範囲の幅, kx)
        self.wy = interp_matrix(y1 - y0, self.ky)                 # (範囲の高さ, ky)
        self.cur = None

    def warp(self, frame, pts):
        """frame（追跡点が pts にあるコマ）を、最初のコマの形に戻した範囲の画像を返す。"""
        g = np.float32(pts).reshape(self.ky, self.kx, 2)          # 格子点の今の位置
        self.cur = g
        mx = self.wy @ g[..., 0] @ self.wx.T                       # 各画素が今のコマのどこにあるか
        my = self.wy @ g[..., 1] @ self.wx.T
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def draw_mesh(self, view, scale):
        if self.cur is None:
            return
        g = np.round(self.cur * scale).astype(np.int32)
        lines = [g[i] for i in range(self.ky)] + [np.ascontiguousarray(g[:, j]) for j in range(self.kx)]
        cv2.polylines(view, lines, False, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- 描画

@functools.lru_cache(maxsize=None)
def color_of(i, n):
    hue = int(170 * i / max(n - 1, 1))
    hsv = np.uint8([[[hue, 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def put(img, text, y, color=(255, 255, 255), x=10):
    # 黒い縁取り。OpenCV 5 では線を太くすると字の幅が変わるので、細い字をずらして重ねる
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (0, -2), (2, 0), (-2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def draw_tracks(view, history, scale, show_trail):
    """history: 古い順の (点の位置, 見えているか)。最後が今のコマ。"""
    pts, vis = history[-1]
    n = len(pts)
    trails = np.round(np.stack([p for p, _ in history], 1) * scale).astype(np.int32)   # (点, コマ, xy)
    for i in range(n):
        col = color_of(i, n)
        if show_trail and len(history) > 1:
            cv2.polylines(view, [trails[i]], False, col, 2, cv2.LINE_AA)
        p = tuple(int(v) for v in trails[i, -1])
        if vis[i]:
            cv2.circle(view, p, 4, col, -1, cv2.LINE_AA)
        else:                                       # 隠れて見えない点（位置は推定）は中抜きの○
            cv2.circle(view, p, 6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(view, p, 6, col, 1, cv2.LINE_AA)


def with_panel(view, live, warped):
    """右側に、上に今のカメラ映像、下に最初のコマの形に戻した画像を並べる。"""
    h, w = view.shape[:2]
    pw = w // 3
    panel = np.full((h, pw, 3), 40, np.uint8)
    lh = pw * live.shape[0] // live.shape[1]
    panel[30:30 + lh] = cv2.resize(live, (pw, lh))
    put(panel, "live (now)", 22, x=6)
    top = 30 + lh + 40
    put(panel, "warped back to 1st frame", top - 10, x=6)
    if warped is not None:
        rh, rw = warped.shape[:2]
        f = min(pw / rw, (h - top) / rh)
        img = cv2.resize(warped, (max(1, int(rw * f)), max(1, int(rh * f))))
        panel[top:top + img.shape[0], :img.shape[1]] = img
    return np.hstack([view, panel])


# ---------------------------------------------------------------- メイン

def resize_to(img, height):
    h, w = img.shape[:2]
    width = max(8, int(round(w * height / h / 8)) * 8)      # 幅は 8 の倍数にそろえる
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description="CoTracker3 によるリアルタイムの点追跡")
    ap.add_argument("source", nargs="?", default="0", help="カメラ番号または動画ファイル")
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()

    is_file = not args.source.isdigit()
    if is_file and not os.path.isfile(args.source):
        sys.exit("動画ファイルが見つかりません: %s" % args.source)
    cap = cv2.VideoCapture(args.source if is_file else int(args.source))
    if not cap.isOpened():
        sys.exit("%s を開けませんでした。" % ("動画ファイル" if is_file else "カメラ %s" % args.source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = 1.0 / fps if is_file and 1 <= fps <= 240 else 0.0   # 動画ファイルは元の速さで再生
    ok, img = cap.read()
    if not ok:
        sys.exit("映像を読めませんでした。")

    print("PyTorch %s" % torch.__version__)
    device = pick_device(args.device)
    height = args.height or (384 if device in ("cuda", "mps") else 256)
    height = max(64, height // 8 * 8)
    width = resize_to(img, height).shape[1]
    model, device = load_model(device, (width, height))
    scale = max(1, round(720 / height))             # 表示は見やすいように拡大する

    rect, drag = None, None                         # 範囲（処理画像の座標）, ドラッグ開始点

    def on_mouse(event, x, y, flags, param):
        nonlocal rect, drag
        x = min(max(int(x / scale), 0), width)
        y = min(max(int(y / scale), 0), height)
        if event == cv2.EVENT_LBUTTONDOWN:
            drag, rect = (x, y), None
        elif event == cv2.EVENT_MOUSEMOVE and drag and flags & cv2.EVENT_FLAG_LBUTTON:
            rect = (min(drag[0], x), min(drag[1], y), max(drag[0], x), max(drag[1], y))
        elif event == cv2.EVENT_LBUTTONUP and drag:
            if rect and (rect[2] - rect[0] < 8 or rect[3] - rect[1] < 8):
                rect = None                         # 小さすぎる範囲は取り消し
            drag = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            rect = None

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)

    tracker, base = None, None
    queue, history, delay, shown = collections.deque(), collections.deque(maxlen=TRAIL), 0.0, None
    show_trail, show_mesh = True, False
    next_t = time.time()
    while True:
        if interval:                                # 動画ファイルは元の速さに合わせる
            next_t = max(next_t + interval, time.time() - interval)
            time.sleep(max(0.0, next_t - time.time()))
        ok, img = cap.read()
        if not ok and is_file:                      # 動画ファイルは最後まで行ったら先頭に戻す
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = cap.read()
        if not ok:
            print("映像を読めませんでした。")
            break
        now = time.time()
        small = resize_to(img, height)

        if tracker is not None and tracker.error:
            print("追跡中にエラーが起きました:", tracker.error)
            tracker = None
        if tracker is None:                         # ---- 範囲の指定
            view = cv2.resize(small, None, fx=scale, fy=scale)
            if rect:
                cv2.rectangle(view, (rect[0] * scale, rect[1] * scale),
                              (rect[2] * scale, rect[3] * scale), (0, 255, 255), 2)
            put(view, "drag: select region (right click: clear)", 24)
            put(view, "Enter/SPACE: track %dx%d grid in %s   q: quit" % (
                args.grid, args.grid, "region" if rect else "whole image"), 48)
            view = with_panel(view, small, None)
        else:                                       # ---- 追跡結果の表示
            tracker.add(small, now)
            while tracker.results:                  # 届いた結果から表示の遅れを見積もる
                item = tracker.results.popleft()
                lag = now - item[1]
                delay = max(lag, 0.9 * delay + 0.1 * lag)
                queue.append(item)
            while len(queue) > 1 and queue[1][1] <= now - delay:   # 遅れの分だけ前のコマを表示
                queue.popleft()
            if queue and queue[0][1] <= now - delay and queue[0] is not shown:
                shown = queue[0]
                history.append((shown[2], shown[3]))
                warped = morph.warp(shown[0], shown[2])
                base = None                                 # 表示するコマが変わったら描き直す
            if shown is None:
                view = cv2.resize(small, None, fx=scale, fy=scale)
                put(view, "starting... (%s)" % device, 24)
                warped = None
            else:
                if base is None:                            # 追跡結果の絵は、変わったときだけ描く
                    base = cv2.resize(shown[0], None, fx=scale, fy=scale)
                    if show_mesh:
                        morph.draw_mesh(base, scale)
                    draw_tracks(base, history, scale, show_trail)
                    put(base, "%s  tracking %.1f fps  delay %.1f s" % (device, tracker.track_fps, delay), 24)
                    put(base, "r: reset  t: trail  m: mesh  q: quit", 48)
                view = base
            view = with_panel(view, small, warped)
        cv2.imshow(WIN, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (13, 10, ord(" ")) and tracker is None:
            points, area, grid = grid_points(rect, (width, height), args.grid)
            print("%dx%d = %d 点を追跡します（デバイス %s, 画像 %dx%d）" % (
                grid[0], grid[1], len(points), device, width, height))
            tracker = Tracker(model, device, small, now, points)
            tracker.start()
            morph, warped, base = Morph(area, grid), None, None
            queue, history, delay, shown = collections.deque(), collections.deque(maxlen=TRAIL), 0.0, None
        if key == ord("r") and tracker is not None:
            tracker.stop = True
            tracker.join()
            tracker, rect = None, None
        if key == ord("t"):
            show_trail, base = not show_trail, None
        if key == ord("m"):
            show_mesh, base = not show_mesh, None
    if tracker is not None:
        tracker.stop = True
        tracker.join()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
