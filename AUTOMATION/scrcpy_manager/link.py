"""Live video and multi-touch over the scrcpy server (protocol of scrcpy 5.x).

A PNG screenshot takes about two seconds on this phone, so gameplay reads the
H.264 stream instead. Touches use scrcpy's control socket because 'adb input'
cannot hold the joystick with one finger while another finger presses a button.
"""
import random
import re
import socket
import struct
import subprocess
import threading
import time

import av

from adb_controller.adb import NO_WINDOW, Adb, PhoneError, find_tool

REMOTE_JAR = "/data/local/tmp/efpt-scrcpy-server.jar"
FLAG_CONFIG = 1 << 62
PTS_MASK = (1 << 61) - 1


class ScrcpyLink:
    def __init__(self, adb=None, max_size=1280, max_fps=30, bit_rate=6_000_000):
        self.adb = adb or Adb()
        self.options = dict(max_size=max_size, max_fps=max_fps, video_bit_rate=bit_rate)
        self.size = (0, 0)
        self.frame = None          # latest BGR image
        self.frame_id = 0
        self.frame_time = 0.0
        self.error = None
        self.alive = False
        self._new = threading.Condition()
        self._send_lock = threading.Lock()
        self.proc = self.video = self.control = None
        self.port = None

    def start(self, timeout=12):
        self.adb.check()
        version = subprocess.run(
            [find_tool("scrcpy.exe"), "--version"], capture_output=True, creationflags=NO_WINDOW
        ).stdout.decode(errors="replace")
        version = re.search(r"scrcpy (\d[\w.]*)", version).group(1)
        self.adb.run("push", find_tool("scrcpy-server"), REMOTE_JAR, timeout=30)
        scid = random.randrange(1, 1 << 31)
        self.port = int(self.adb.run("forward", "tcp:0", f"localabstract:scrcpy_{scid:08x}"))
        args = " ".join(f"{k}={v}" for k, v in self.options.items())
        self.proc = subprocess.Popen(
            [self.adb.exe, "-s", self.adb.serial, "shell",
             f"CLASSPATH={REMOTE_JAR} app_process / com.genymobile.scrcpy.Server {version} "
             f"scid={scid:08x} log_level=warn tunnel_forward=true audio=false control=true "
             f"clipboard_autosync=false stay_awake=true {args}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        try:
            self.video = self._connect_first(timeout)
            self.control = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            self.control.settimeout(None)
            self.control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._read(64)  # device name
            self._read(4)   # codec id
        except (OSError, EOFError) as exc:
            self.stop()
            raise PhoneError(f"Could not open the live phone link: {exc}") from exc
        self.alive = True
        threading.Thread(target=self._video_loop, daemon=True).start()
        threading.Thread(target=self._drain_control, daemon=True).start()
        if self.wait_frame(0, timeout) is None:
            self.stop()
            raise PhoneError(f"No picture arrived from the phone. {self.error or 'Is its screen on?'}")
        return self

    def _connect_first(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            try:
                if sock.recv(1) == b"\0":
                    sock.settimeout(None)
                    return sock
            except OSError:
                pass
            sock.close()
            time.sleep(0.1)
        raise EOFError("the scrcpy server did not start")

    def _read(self, count):
        data = bytearray()
        while len(data) < count:
            chunk = self.video.recv(count - len(data))
            if not chunk:
                raise EOFError("the video stream ended")
            data += chunk
        return bytes(data)

    def _video_loop(self):
        codec, config = None, b""
        try:
            while self.alive:
                header = self._read(12)
                first, second, third = struct.unpack(">III", header)
                if first >> 31:  # session header: new video size, e.g. after rotation
                    self.size = (second, third)
                    continue
                flags, length = struct.unpack(">QI", header)
                data = self._read(length)
                if flags & FLAG_CONFIG:
                    config = data
                    codec = av.CodecContext.create("h264", "r")
                    codec.thread_type = "NONE"
                    codec.options = {"flags": "low_delay"}
                    continue
                if codec is None:
                    continue
                packet = av.Packet(config + data)
                packet.pts = flags & PTS_MASK
                config = b""
                for image in codec.decode(packet):
                    array = image.to_ndarray(format="bgr24")
                    with self._new:
                        self.frame = array
                        self.frame_id += 1
                        self.frame_time = time.time()
                        self._new.notify_all()
        except Exception as exc:  # any failure here means the link is gone
            if self.alive:
                self.error = str(exc)
        finally:
            self.alive = False
            with self._new:
                self._new.notify_all()

    def _drain_control(self):
        try:
            while self.control.recv(4096):
                pass
        except OSError:
            pass

    def wait_frame(self, after_id=None, timeout=2.0):
        """Newest frame with an id above after_id, or None on timeout."""
        with self._new:
            if after_id is None:
                return self.frame
            self._new.wait_for(lambda: self.frame_id > after_id or not self.alive, timeout)
            return self.frame if self.frame_id > after_id else None

    def touch(self, action, pointer, nx, ny):
        """action 0=down 1=up 2=move. nx, ny are fractions (0..1) of the landscape screen."""
        if not self.alive:
            raise PhoneError(f"The phone link is closed. {self.error or ''}".strip())
        width, height = self.size
        x = min(max(int(nx * width), 0), width - 1)
        y = min(max(int(ny * height), 0), height - 1)
        message = struct.pack(
            ">BBQiiHHHII", 2, action, pointer, x, y, width, height,
            0 if action == 1 else 0xFFFF, 0, 0,
        )
        with self._send_lock:
            self.control.sendall(message)

    def stop(self):
        self.alive = False
        for sock in (self.control, self.video):
            if sock:
                try:
                    sock.close()
                except OSError:
                    pass
        if self.proc:
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.port:
            self.adb.raw("-s", self.adb.serial, "forward", "--remove", f"tcp:{self.port}")
            self.port = None
