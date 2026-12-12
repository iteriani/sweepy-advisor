from __future__ import annotations

import threading
import time
from typing import Any, Callable

import msgpack

# Exact IL2CPP hook from SweepTosher/dumper targeting Gallop.HttpHelper
HOOK_JS = r"""
var ga = Process.findModuleByName('GameAssembly.dll');
if (ga) {
    var il2cpp_domain_get = new NativeFunction(ga.findExportByName('il2cpp_domain_get'), 'pointer', []);
    var il2cpp_domain_get_assemblies = new NativeFunction(ga.findExportByName('il2cpp_domain_get_assemblies'), 'pointer', ['pointer', 'pointer']);
    var il2cpp_assembly_get_image = new NativeFunction(ga.findExportByName('il2cpp_assembly_get_image'), 'pointer', ['pointer']);
    var il2cpp_class_from_name = new NativeFunction(ga.findExportByName('il2cpp_class_from_name'), 'pointer', ['pointer', 'pointer', 'pointer']);
    var il2cpp_class_get_method_from_name = new NativeFunction(ga.findExportByName('il2cpp_class_get_method_from_name'), 'pointer', ['pointer', 'pointer', 'int']);
    var il2cpp_array_length_fn = new NativeFunction(ga.findExportByName('il2cpp_array_length'), 'uint', ['pointer']);

    var il2cpp_array_addr = null;
    var arrayAddrExport = ga.findExportByName('il2cpp_array_addr_with_size');
    if (arrayAddrExport) {
        il2cpp_array_addr = new NativeFunction(arrayAddrExport, 'pointer', ['pointer', 'int', 'uint']);
    }

    var domain = il2cpp_domain_get();
    var sizeOut = Memory.alloc(4);
    var assemblies = il2cpp_domain_get_assemblies(domain, sizeOut);
    var assemblyCount = sizeOut.readU32();

    var nsPtr = Memory.allocUtf8String('Gallop');
    var cnPtr = Memory.allocUtf8String('HttpHelper');
    var foundClass = null;

    for (var i = 0; i < assemblyCount && !foundClass; i++) {
        var assembly = assemblies.add(i * Process.pointerSize).readPointer();
        var image = il2cpp_assembly_get_image(assembly);
        var klass = il2cpp_class_from_name(image, nsPtr, cnPtr);
        if (!klass.isNull()) { foundClass = klass; }
    }

    if (foundClass) {
        function readManagedArray(arr) {
            if (!arr || arr.isNull()) return null;
            var len = il2cpp_array_length_fn(arr);
            if (len <= 0 || len > 50 * 1024 * 1024) return null;
            var dataPtr = il2cpp_array_addr ? il2cpp_array_addr(arr, 1, 0) : arr.add(0x20);
            return dataPtr.readByteArray(len);
        }

        var hooked = [];
        var decompName = Memory.allocUtf8String('DecompressResponse');
        var decompMethod = il2cpp_class_get_method_from_name(foundClass, decompName, 1);
        if (!decompMethod.isNull()) {
            Interceptor.attach(decompMethod.readPointer(), {
                onLeave: function(retval) {
                    if (!retval.isNull()) {
                        try {
                            var data = readManagedArray(retval);
                            if (data) send({t: 'R'}, data);
                        } catch(e) {
                            send({t: 'ERR', where: 'DecompressResponse', msg: '' + e});
                        }
                    }
                }
            });
            hooked.push('DecompressResponse');
        }

        var compName = Memory.allocUtf8String('CompressRequest');
        var compMethod = il2cpp_class_get_method_from_name(foundClass, compName, 1);
        if (!compMethod.isNull()) {
            Interceptor.attach(compMethod.readPointer(), {
                onEnter: function(args) {
                    try {
                        var data = readManagedArray(args[0]);
                        if (data) send({t: 'Q'}, data);
                    } catch(e) {
                        try {
                            var data2 = readManagedArray(args[1]);
                            if (data2) send({t: 'Q'}, data2);
                        } catch(e2) {}
                    }
                }
            });
            hooked.push('CompressRequest');
        }
        send({t: 'STATUS', ok: hooked.length > 0, hooked: hooked});
    } else {
        send({t: 'STATUS', ok: false, error: 'Gallop.HttpHelper not found'});
    }
} else {
    send({t: 'STATUS', ok: false, error: 'GameAssembly.dll not loaded yet'});
}
"""


def _unpack_one(buf: bytes) -> Any:
    try:
        return msgpack.unpackb(buf, raw=False, strict_map_key=False, unicode_errors="replace")
    except msgpack.ExtraData as exc:
        if isinstance(exc.unpacked, dict):
            return exc.unpacked
        raise


def decode_msgpack(data: bytes | bytearray | memoryview, *, is_request: bool = False) -> Any:
    raw = bytes(data)
    if not raw:
        return None
    if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
        try:
            import gzip
            raw = gzip.decompress(raw)
        except Exception:
            pass
    try:
        return _unpack_one(raw)
    except Exception:
        pass

    if len(raw) >= 4:
        offset = int.from_bytes(raw[:4], "little")
        if is_request:
            header_size = 4 + offset
            if 0 < header_size < len(raw):
                try:
                    return _unpack_one(raw[header_size:])
                except Exception:
                    pass
        if 0 < offset <= len(raw) - 4:
            try:
                return _unpack_one(raw[4 : 4 + offset])
            except Exception:
                pass
    return None


class FridaInterceptor:
    """Attaches to UmamusumePrettyDerby.exe via Frida and forwards decoded msgpack traffic."""

    def __init__(
        self,
        process_name: str,
        on_packet: Callable[[Any, bool], None],
        on_status: Callable[[str, str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.process_name = process_name
        self.on_packet = on_packet
        self.on_status = on_status
        self.on_log = on_log
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._session: Any = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="frida-hook", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        session = self._session
        self._session = None
        if session is not None:
            try:
                session.detach()
            except Exception:
                pass

    def _emit_status(self, state: str, detail: str) -> None:
        if callable(self.on_status):
            try:
                self.on_status(state, detail)
            except Exception:
                pass

    def _emit_log(self, msg: str) -> None:
        if callable(self.on_log):
            try:
                self.on_log(msg)
            except Exception:
                pass

    def _loop(self) -> None:
        try:
            import frida
        except ImportError as exc:
            self._emit_status("error", f"frida not installed: {exc}")
            return

        while not self._stop_event.is_set():
            self._emit_status("waiting", f"Waiting for {self.process_name}...")
            detached_event = threading.Event()
            session = None
            script = None
            try:
                session = frida.attach(self.process_name)
                self._session = session

                def _on_detached(reason: str, _crash: Any = None) -> None:
                    self._emit_status("waiting", f"Game detached ({reason}); waiting...")
                    detached_event.set()

                session.on("detached", _on_detached)

                def _on_message(message: dict[str, Any], data: bytes | None) -> None:
                    if message.get("type") == "error":
                        self._emit_log(f"[Frida JS Error] {message.get('description') or message}")
                        return
                    if message.get("type") != "send":
                        return
                    payload = message.get("payload") or {}
                    tag = payload.get("t")
                    if tag == "STATUS":
                        if payload.get("ok"):
                            hooks = ", ".join(payload.get("hooked") or [])
                            self._emit_status("connected", f"Attached ({hooks})")
                        else:
                            self._emit_status("error", str(payload.get("error") or "Hook failed"))
                        return
                    if tag == "ERR":
                        self._emit_log(f"[Frida Hook Err] {payload.get('where')}: {payload.get('msg')}")
                        return
                    if data is None or tag not in ("Q", "R"):
                        return
                    is_request = tag == "Q"
                    decoded = decode_msgpack(data, is_request=is_request)
                    if decoded is None:
                        if not is_request:
                            head = bytes(data[:12]).hex()
                            self._emit_log(f"[Frida] Could not decode R ({len(data)}B, head={head})")
                        return
                    try:
                        self.on_packet(decoded, is_request)
                    except Exception as exc:
                        self._emit_log(f"[Frida] Packet handler error ({tag}): {type(exc).__name__}: {exc}")

                script = session.create_script(HOOK_JS)
                script.on("message", _on_message)
                script.load()
                self._emit_status("connected", f"Attached to {self.process_name}")

                while not self._stop_event.is_set() and not detached_event.is_set():
                    detached_event.wait(timeout=0.5)
            except Exception as exc:
                msg = str(exc)
                if "unable to find process" in msg.lower() or "process not found" in msg.lower():
                    self._emit_status("waiting", f"Waiting for {self.process_name}...")
                else:
                    self._emit_status("error", f"Frida attach error: {msg[:120]}")
            finally:
                if script is not None:
                    try:
                        script.unload()
                    except Exception:
                        pass
                if session is not None:
                    try:
                        session.detach()
                    except Exception:
                        pass
                self._session = None

            if not self._stop_event.is_set():
                self._stop_event.wait(timeout=3.0)
