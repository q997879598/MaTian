"""Local single-frame monitor. Original System1228 files remain read-only."""

from pathlib import Path
import sys, argparse, json, time, threading, base64, hashlib
from http.server import ThreadingHTTPServer

H = Path(__file__).resolve().parent
W = H.parent / "System1228"
sys.path.insert(0, str(W))
import serve_261228 as old

busy = threading.Lock()


def page():
    src = (W / "System1228_261228.html").read_text(encoding="utf8")
    gallery = src.split("<script>const scenes=")[1].split(";</script>")[0]
    return (
        (H / "monitor_261230.html")
        .read_text(encoding="utf8")
        .replace("@@geometry@@", (W / "geometry_261228.js").read_text(encoding="utf8"))
        .replace("@@zones@@", (H / "zones_261230.js").read_text(encoding="utf8"))
        .replace("@@gallery@@", gallery)
        .encode()
    )


def snap(path):
    stamp = path.stat()
    if not 0 < stamp.st_size <= 20 * 1024**2:
        raise ValueError("size")
    data = path.read_bytes()
    after = path.stat()
    if (
        stamp.st_mtime_ns != after.st_mtime_ns
        or stamp.st_ino != after.st_ino
        or len(data) != stamp.st_size
    ):
        raise ValueError("writing")
    return data, stamp.st_mtime_ns / 1e6


def uri(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


class Handler(old.Handler):
    def do_GET(self):
        if not self.allowed():
            return self.reply(403)
        if self.path == "/":
            return self.reply(200, self.server.page, "text/html; charset=utf-8")
        if self.path == "/mode":
            return self.reply(
                200, json.dumps(dict(live=bool(self.server.args.image))).encode(), "application/json"
            )
        return self.reply(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-System1228") != "1" or self.path != "/sample":
            return self.reply(403)
        args = self.server.args
        if not args.image:
            return self.reply(404)
        if not busy.acquire(blocking=False):
            return self.reply(409)
        try:
            t = time.monotonic()
            raw, stamp = snap(args.image)
            if not -1 <= time.time() - stamp / 1000 <= args.max_age:
                return self.reply(410)
            dig = hashlib.sha256(raw).hexdigest()
            if self.headers.get("X-Previous") == dig and self.headers.get("X-Stamp") == str(stamp):
                return self.reply(204)
            start = time.monotonic()
            frame = old.prepare(raw)
            split = time.monotonic()
            if args.gpu:
                mask = old.predict(frame)
            else:
                mask, mt = snap(args.mask)
                if abs(mt - stamp) > args.sync_ms:
                    return self.reply(412)
                with old.Image.open(old.BytesIO(mask), formats=("PNG",)) as labels:
                    if labels.mode != "L":
                        raise ValueError("mask")
                    mask = old.encode(old.np.asarray(labels), frame.shape[:2])
            end = time.monotonic()
            if time.time() - stamp / 1000 > args.max_age:
                return self.reply(410)
            photo = old.BytesIO()
            old.Image.fromarray(frame[:, :, ::-1]).save(photo, "PNG")
            data = dict(
                key=dig[:12],
                sha256=dig,
                stamp=stamp,
                calibration=self.server.config,
                im=uri(photo.getvalue()),
                mask=uri(mask),
                source="#19580" if args.gpu else "外部标签",
                read_ms=1000 * (start - t),
                preprocess_ms=1000 * (split - start),
                model_ms=1000 * (end - split) if args.gpu else None,
                label_ms=1000 * (end - split) if not args.gpu else None,
            )
            return self.reply(200, json.dumps(data).encode(), "application/json")
        except (
            ValueError,
            FileNotFoundError,
            old.Image.DecompressionBombError,
            old.UnidentifiedImageError,
        ):
            return self.reply(422)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            return self.reply(500)
        finally:
            busy.release()


def server(a):
    if bool(a.image) != bool(a.mask or a.gpu) or (a.mask and a.gpu):
        raise ValueError("Use --image with exactly one of --mask or --gpu")
    if a.gpu:
        old.init_gpu()
    s = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    s.page = page()
    s.config = json.loads(a.camera.read_text()) if a.camera else None
    s.args = a
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["image", "mask", "camera"]:
        p.add_argument("--" + k, type=Path)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--max-age", type=float, default=30)
    p.add_argument("--sync-ms", type=float, default=500)
    p.add_argument("--port", type=int, default=8730)
    with server(p.parse_args()) as s:
        print("http://127.0.0.1:" + str(s.server_port), flush=True)
        s.serve_forever()
