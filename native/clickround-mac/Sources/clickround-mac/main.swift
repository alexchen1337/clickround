import AppKit
import AVFoundation
import ClickroundCore
import CoreGraphics
import Darwin
import Foundation

private struct DaemonCLIOptions: Sendable {
    var socketPath: String = "/tmp/clickround.sock"
    var shmName: String = "/clickround_frames"
    var fps: Int = 15
    var width: Int = 1280
    var height: Int = 800
    var doctorMode: Bool = false

    static func parse(_ arguments: [String]) throws -> DaemonCLIOptions {
        var opts = DaemonCLIOptions()
        var idx = 1
        while idx < arguments.count {
            let arg = arguments[idx]
            switch arg {
            case "--socket":
                idx += 1
                guard idx < arguments.count else {
                    throw CommandError.invalidParams("Missing value for --socket")
                }
                opts.socketPath = arguments[idx]
            case "--shm":
                idx += 1
                guard idx < arguments.count else {
                    throw CommandError.invalidParams("Missing value for --shm")
                }
                opts.shmName = arguments[idx]
            case "--fps":
                idx += 1
                guard idx < arguments.count, let v = Int(arguments[idx]), v > 0 else {
                    throw CommandError.invalidParams("Invalid value for --fps")
                }
                opts.fps = v
            case "--width":
                idx += 1
                guard idx < arguments.count, let v = Int(arguments[idx]), v > 0 else {
                    throw CommandError.invalidParams("Invalid value for --width")
                }
                opts.width = v
            case "--height":
                idx += 1
                guard idx < arguments.count, let v = Int(arguments[idx]), v > 0 else {
                    throw CommandError.invalidParams("Invalid value for --height")
                }
                opts.height = v
            case "--doctor":
                opts.doctorMode = true
            case "--help", "-h":
                print(
                    "Usage: clickround-mac [--socket <path>] [--shm <name>] [--fps <int>] [--width <int>] [--height <int>] [--doctor]"
                )
                exit(0)
            default:
                throw CommandError.invalidParams("Unknown argument: \(arg)")
            }
            idx += 1
        }
        return opts
    }
}

private enum CommandError: Error, Sendable {
    case unknownOp(String)
    case invalidParams(String)
    case appNotFound(String)
    case launchFailed(String)

    var message: String {
        switch self {
        case .unknownOp(let op):
            return "unknown_op: \(op)"
        case .invalidParams(let msg):
            return "invalid_params: \(msg)"
        case .appNotFound(let target):
            return "app_not_found: \(target)"
        case .launchFailed(let msg):
            return "launch_failed: \(msg)"
        }
    }
}

private final class OpenAppBox: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Result<(String, Int), Error>?

    func set(_ value: Result<(String, Int), Error>) {
        lock.lock()
        result = value
        lock.unlock()
    }

    func get() -> Result<(String, Int), Error>? {
        lock.lock()
        defer { lock.unlock() }
        return result
    }
}

private func buildDoctorReport() -> [String: JSONValue] {
    let mainID = CGMainDisplayID()
    let bounds = CGDisplayBounds(mainID)
    let displayWidth = Int(bounds.size.width.rounded())
    let displayHeight = Int(bounds.size.height.rounded())

    var scaleFactor = 1.0
    if let mode = CGDisplayCopyDisplayMode(mainID), bounds.size.width > 0 {
        let ratio = Double(mode.pixelWidth) / Double(bounds.size.width)
        if ratio > 0 {
            scaleFactor = ratio
        }
    }

    return [
        "screen_recording": .bool(CGPreflightScreenCaptureAccess()),
        "accessibility": .bool(AccessibilityBridge.isTrusted()),
        "microphone": .bool(AudioCapture.hasMicrophonePermission()),
        "event_tap_listen": .bool(HumanYieldTap.canCreateListenTap()),
        "display_width": .int(displayWidth),
        "display_height": .int(displayHeight),
        "scale_factor": .double(scaleFactor),
    ]
}

private func describeError(_ error: Error) -> String {
    switch error {
    case let err as CommandError:
        return err.message
    case let err as InputError:
        switch err {
        case .humanOverrideActive:
            return "human_override_active"
        case .humanInterrupted:
            return "human_interrupted"
        case .invalidKey(let key):
            return "invalid_key: \(key)"
        case .eventCreationFailed:
            return "event_creation_failed"
        }
    case let err as ScreenStreamerError:
        switch err {
        case .permissionDenied:
            return "screen_recording_permission_denied"
        case .noDisplayFound:
            return "no_display_found"
        case .alreadyRunning:
            return "stream_already_running"
        case .startFailed(let msg):
            return "stream_start_failed: \(msg)"
        }
    case let err as AudioCaptureError:
        switch err {
        case .permissionDenied:
            return "microphone_permission_denied"
        case .noInputDevice:
            return "no_audio_input_device"
        case .formatUnavailable:
            return "audio_format_unavailable"
        case .alreadyRunning:
            return "audio_already_running"
        }
    case let err as AccessibilityError:
        switch err {
        case .notTrusted:
            return "accessibility_permission_denied"
        }
    case let err as SharedFrameRingError:
        return "shared_frame_ring_error: \(err)"
    default:
        return error.localizedDescription
    }
}

private final class ClientConnection: @unchecked Sendable {
    let id: UInt64
    private let fd: Int32
    private let writeLock = NSLock()
    private var closed: Bool = false

    init(id: UInt64, fd: Int32) {
        self.id = id
        self.fd = fd
    }

    var isClosed: Bool {
        writeLock.lock()
        defer { writeLock.unlock() }
        return closed
    }

    func sendFrameData(_ data: Data) -> Bool {
        writeLock.lock()
        defer { writeLock.unlock() }
        guard !closed else { return false }

        let success = data.withUnsafeBytes { rawBuf -> Bool in
            guard let base = rawBuf.baseAddress else { return true }
            var sent = 0
            let total = rawBuf.count
            while sent < total {
                let n = Darwin.write(fd, base.advanced(by: sent), total - sent)
                if n > 0 {
                    sent += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    return false
                }
            }
            return true
        }

        if !success {
            closeLocked()
        }
        return success
    }

    func close() {
        writeLock.lock()
        closeLocked()
        writeLock.unlock()
    }

    private func closeLocked() {
        guard !closed else { return }
        closed = true
        _ = Darwin.shutdown(fd, SHUT_RDWR)
        _ = Darwin.close(fd)
    }
}

private final class DaemonRuntime: @unchecked Sendable {
    private let options: DaemonCLIOptions
    private let ring: SharedFrameRing
    private let overlayHUD: OverlayHUD
    private let humanYieldTap: HumanYieldTap
    private let inputController: InputController
    private let accessibilityBridge: AccessibilityBridge
    private let screenStreamer: ScreenStreamer
    private let audioCapture: AudioCapture

    private let acceptQueue = DispatchQueue(label: "com.clickround.uds.accept")
    private let clientQueue = DispatchQueue(label: "com.clickround.uds.clients", attributes: .concurrent)
    private let broadcastQueue = DispatchQueue(label: "com.clickround.uds.broadcast", qos: .userInteractive)

    private let serverLock = NSLock()
    private var serverFd: Int32 = -1
    private var shuttingDown: Bool = false

    private let clientsLock = NSLock()
    private var clients: [UInt64: ClientConnection] = [:]
    private var nextClientId: UInt64 = 1

    init(options: DaemonCLIOptions, ring: SharedFrameRing, overlayHUD: OverlayHUD) {
        self.options = options
        self.ring = ring
        self.overlayHUD = overlayHUD

        let tap = HumanYieldTap(ring: ring)
        self.humanYieldTap = tap
        self.inputController = InputController(humanYieldChecker: {
            tap.isHumanOverride
        })
        self.accessibilityBridge = AccessibilityBridge()
        self.screenStreamer = ScreenStreamer(ring: ring)
        self.audioCapture = AudioCapture()

        tap.setOnInterrupt { [weak self] reason, x, y, timestampNs in
            self?.emitEvent(
                DaemonEvent(
                    event: "human_interrupt",
                    data: [
                        "reason": .string(reason),
                        "x": .double(x),
                        "y": .double(y),
                        "timestamp_ns": JSONValue.from(timestampNs),
                    ]
                )
            )
        }

        screenStreamer.setOnFrameReady { [weak self] seq, slot, dirtyTiles, totalTiles, frameHash in
            self?.emitEvent(
                DaemonEvent(
                    event: "frame_ready",
                    data: [
                        "seq": JSONValue.from(seq),
                        "slot": .int(slot),
                        "dirty_tiles": .int(Int(dirtyTiles)),
                        "total_tiles": .int(Int(totalTiles)),
                        "frame_hash": JSONValue.from(frameHash),
                    ]
                )
            )
        }

        audioCapture.setOnFrame { [weak self] frame in
            self?.broadcastRawFrame(WireCodec.encodeAudioFrame(frame))
        }
    }

    func start() throws {
        _ = humanYieldTap.start()
        try startUnixSocketServer()
    }

    func shutdown() {
        serverLock.lock()
        if shuttingDown {
            serverLock.unlock()
            return
        }
        shuttingDown = true
        let sfd = serverFd
        serverFd = -1
        serverLock.unlock()

        if sfd >= 0 {
            _ = Darwin.shutdown(sfd, SHUT_RDWR)
            _ = Darwin.close(sfd)
        }
        _ = options.socketPath.withCString { Darwin.unlink($0) }

        screenStreamer.stop()
        audioCapture.stop()
        humanYieldTap.stop()
        overlayHUD.hide()

        clientsLock.lock()
        let activeClients = Array(clients.values)
        clients.removeAll()
        clientsLock.unlock()

        for client in activeClients {
            client.close()
        }

        ring.close()

        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                NSApplication.shared.terminate(nil)
            }
        }
    }

    private func startUnixSocketServer() throws {
        let socketPath = options.socketPath
        _ = socketPath.withCString { Darwin.unlink($0) }

        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        var noSigPipe: Int32 = 1
        _ = setsockopt(
            fd,
            SOL_SOCKET,
            SO_NOSIGPIPE,
            &noSigPipe,
            socklen_t(MemoryLayout<Int32>.size)
        )

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathCString = socketPath.utf8CString
        let maxSunPath = MemoryLayout.size(ofValue: addr.sun_path)
        guard pathCString.count <= maxSunPath else {
            _ = Darwin.close(fd)
            throw CommandError.invalidParams("Socket path exceeds UNIX socket sun_path limit")
        }

        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: pathCString.count) { dst in
                for (i, ch) in pathCString.enumerated() {
                    dst[i] = ch
                }
            }
        }
        addr.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)

        let bindResult = withUnsafePointer(to: &addr) { addrPtr in
            addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bindResult == 0 else {
            let err = errno
            _ = Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        _ = socketPath.withCString { Darwin.chmod($0, mode_t(0o600)) }

        guard Darwin.listen(fd, 16) == 0 else {
            let err = errno
            _ = Darwin.close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        serverLock.lock()
        serverFd = fd
        serverLock.unlock()

        acceptQueue.async { [weak self] in
            self?.acceptLoop(listenFd: fd)
        }
    }

    private func acceptLoop(listenFd: Int32) {
        while true {
            serverLock.lock()
            let stopping = shuttingDown
            serverLock.unlock()
            if stopping { break }

            var clientAddr = sockaddr_un()
            var clientLen = socklen_t(MemoryLayout<sockaddr_un>.size)
            let clientFd = withUnsafeMutablePointer(to: &clientAddr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                    Darwin.accept(listenFd, sockPtr, &clientLen)
                }
            }

            if clientFd < 0 {
                if errno == EINTR { continue }
                break
            }

            var noSigPipe: Int32 = 1
            _ = setsockopt(
                clientFd,
                SOL_SOCKET,
                SO_NOSIGPIPE,
                &noSigPipe,
                socklen_t(MemoryLayout<Int32>.size)
            )
            var sndTimeout = timeval(tv_sec: 0, tv_usec: 500_000)
            _ = setsockopt(
                clientFd,
                SOL_SOCKET,
                SO_SNDTIMEO,
                &sndTimeout,
                socklen_t(MemoryLayout<timeval>.size)
            )

            clientsLock.lock()
            let cid = nextClientId
            nextClientId &+= 1
            let conn = ClientConnection(id: cid, fd: clientFd)
            clients[cid] = conn
            clientsLock.unlock()

            clientQueue.async { [weak self] in
                self?.serveClient(conn, fd: clientFd)
            }
        }
    }

    private func serveClient(_ conn: ClientConnection, fd: Int32) {
        var decoder = WireFrameDecoder()
        var readBuffer = [UInt8](repeating: 0, count: 65_536)
        let jsonDecoder = JSONDecoder()

        defer {
            clientsLock.lock()
            clients.removeValue(forKey: conn.id)
            clientsLock.unlock()
            conn.close()
        }

        while true {
            let n = readBuffer.withUnsafeMutableBytes { rawBuf -> ssize_t in
                guard let base = rawBuf.baseAddress else { return -1 }
                return Darwin.read(fd, base, rawBuf.count)
            }

            if n < 0 {
                if errno == EINTR { continue }
                break
            }
            if n == 0 {
                break
            }

            let frames = decoder.append(Data(readBuffer[0..<Int(n)]))
            for (msgType, payload) in frames {
                guard msgType == .jsonCommand else { continue }
                let startNs = DispatchTime.now().uptimeNanoseconds

                do {
                    let cmd = try jsonDecoder.decode(DaemonCommand.self, from: payload)
                    let (result, shouldShutdown) = try handleCommand(cmd)
                    let latencyUs = Int((DispatchTime.now().uptimeNanoseconds &- startNs) / 1_000)
                    let resp = DaemonResponse(
                        id: cmd.id,
                        ok: true,
                        result: result,
                        error: nil,
                        latencyUs: latencyUs
                    )
                    if let encoded = try? WireCodec.encodeJSONResponse(resp) {
                        _ = conn.sendFrameData(encoded)
                    }
                    if shouldShutdown {
                        shutdown()
                        return
                    }
                } catch {
                    let cmdId = (try? jsonDecoder.decode(DaemonCommand.self, from: payload).id) ?? ""
                    let latencyUs = Int((DispatchTime.now().uptimeNanoseconds &- startNs) / 1_000)
                    let resp = DaemonResponse(
                        id: cmdId,
                        ok: false,
                        result: nil,
                        error: describeError(error),
                        latencyUs: latencyUs
                    )
                    if let encoded = try? WireCodec.encodeJSONResponse(resp) {
                        _ = conn.sendFrameData(encoded)
                    }
                }
            }
        }
    }

    private func emitEvent(_ event: DaemonEvent) {
        guard let encoded = try? WireCodec.encodeJSONEvent(event) else { return }
        broadcastRawFrame(encoded)
    }

    private func broadcastRawFrame(_ data: Data) {
        broadcastQueue.async { [weak self] in
            guard let self else { return }
            self.clientsLock.lock()
            let snapshot = Array(self.clients.values)
            self.clientsLock.unlock()

            guard !snapshot.isEmpty else { return }

            var deadIDs: [UInt64] = []
            for client in snapshot {
                if !client.sendFrameData(data) {
                    deadIDs.append(client.id)
                }
            }

            if !deadIDs.isEmpty {
                self.clientsLock.lock()
                for id in deadIDs {
                    self.clients.removeValue(forKey: id)
                }
                self.clientsLock.unlock()
            }
        }
    }

    private func handleCommand(_ cmd: DaemonCommand) throws -> ([String: JSONValue], Bool) {
        let p = cmd.params

        switch cmd.op {
        case "ping":
            return (
                [
                    "pong": .bool(true),
                    "pid": .int(Int(ProcessInfo.processInfo.processIdentifier)),
                    "human_override": .bool(humanYieldTap.isHumanOverride),
                ],
                false
            )

        case "doctor":
            return (buildDoctorReport(), false)

        case "start_stream":
            let fps = p["fps"]?.intVal ?? options.fps
            let width = p["width"]?.intVal ?? options.width
            let height = p["height"]?.intVal ?? options.height
            let started = try screenStreamer.start(fps: fps, width: width, height: height)
            return (
                [
                    "streaming": .bool(true),
                    "fps": .int(started.fps),
                    "width": .int(started.width),
                    "height": .int(started.height),
                    "shm": .string(SharedFrameRing.normalizeShmName(options.shmName)),
                ],
                false
            )

        case "stop_stream":
            screenStreamer.stop()
            return (["streaming": .bool(false)], false)

        case "start_audio":
            let sampleRate = p["sample_rate"]?.doubleVal ?? AudioCapture.sampleRate
            let chunkMs = p["chunk_ms"]?.intVal ?? 20
            let started = try audioCapture.start(sampleRate: sampleRate, chunkMs: chunkMs)
            return (
                [
                    "recording": .bool(true),
                    "sample_rate": .int(started.sampleRate),
                    "chunk_samples": .int(started.chunkSamples),
                ],
                false
            )

        case "stop_audio":
            audioCapture.stop()
            return (["recording": .bool(false)], false)

        case "clear_human_override":
            humanYieldTap.clearHumanOverride()
            return (["human_override": .bool(false)], false)

        case "click":
            let x = try requireDouble(p, key: "x")
            let y = try requireDouble(p, key: "y")
            let normalized = p["normalized"]?.boolVal ?? false
            let button = try parseMouseButton(p["button"]?.stringVal)
            let clicks = p["count"]?.intVal ?? p["clicks"]?.intVal ?? 1
            let speed = try parseMouseSpeed(p["speed"]?.stringVal, defaultSpeed: .fast)
            let pt = InputController.resolveScreenPoint(x: x, y: y, normalized: normalized)
            try inputController.click(at: pt, button: button, clicks: clicks, speed: speed)
            return (
                [
                    "clicked": .bool(true),
                    "x": .double(Double(pt.x)),
                    "y": .double(Double(pt.y)),
                    "button": .string(button.rawValue),
                    "clicks": .int(max(1, clicks)),
                    "count": .int(max(1, clicks)),
                ],
                false
            )

        case "move":
            let x = try requireDouble(p, key: "x")
            let y = try requireDouble(p, key: "y")
            let normalized = p["normalized"]?.boolVal ?? false
            let speed = try parseMouseSpeed(p["speed"]?.stringVal, defaultSpeed: .fast)
            let pt = InputController.resolveScreenPoint(x: x, y: y, normalized: normalized)
            try inputController.move(to: pt, speed: speed)
            return (
                [
                    "moved": .bool(true),
                    "x": .double(Double(pt.x)),
                    "y": .double(Double(pt.y)),
                ],
                false
            )

        case "drag":
            let fromX = try requireDoubleAny(p, keys: ["from_x", "x1", "start_x"])
            let fromY = try requireDoubleAny(p, keys: ["from_y", "y1", "start_y"])
            let toX = try requireDoubleAny(p, keys: ["to_x", "x2", "end_x"])
            let toY = try requireDoubleAny(p, keys: ["to_y", "y2", "end_y"])
            let normalized = p["normalized"]?.boolVal ?? false
            let button = try parseMouseButton(p["button"]?.stringVal)
            let speed = try parseMouseSpeed(p["speed"]?.stringVal, defaultSpeed: .natural)
            let startPt = InputController.resolveScreenPoint(x: fromX, y: fromY, normalized: normalized)
            let endPt = InputController.resolveScreenPoint(x: toX, y: toY, normalized: normalized)
            try inputController.drag(from: startPt, to: endPt, button: button, speed: speed)
            return (
                [
                    "dragged": .bool(true),
                    "from_x": .double(Double(startPt.x)),
                    "from_y": .double(Double(startPt.y)),
                    "to_x": .double(Double(endPt.x)),
                    "to_y": .double(Double(endPt.y)),
                ],
                false
            )

        case "scroll":
            let normalized = p["normalized"]?.boolVal ?? false
            let point: CGPoint?
            if let x = p["x"]?.doubleVal, let y = p["y"]?.doubleVal {
                point = InputController.resolveScreenPoint(x: x, y: y, normalized: normalized)
            } else {
                point = nil
            }
            let deltaX = p["delta_x"]?.doubleVal ?? p["dx"]?.doubleVal ?? 0.0
            let deltaY = p["delta_y"]?.doubleVal ?? p["dy"]?.doubleVal ?? 0.0
            try inputController.scroll(at: point, deltaX: deltaX, deltaY: deltaY)
            return (
                [
                    "scrolled": .bool(true),
                    "delta_x": .double(deltaX),
                    "delta_y": .double(deltaY),
                ],
                false
            )

        case "type_text":
            guard let text = p["text"]?.stringVal else {
                throw CommandError.invalidParams("Missing string param 'text'")
            }
            let delayMs = p["interval_ms"]?.doubleVal ?? p["delay_ms"]?.doubleVal ?? 0.0
            try inputController.typeText(text, delayMs: delayMs)
            return (["typed": .bool(true), "length": .int(text.count)], false)

        case "key_combo":
            let keys: [String]
            if let arr = p["keys"]?.arrayVal {
                keys = arr.compactMap { $0.stringVal }
                guard !keys.isEmpty else {
                    throw CommandError.invalidParams("Empty 'keys' array")
                }
            } else if let combo = p["combo"]?.stringVal {
                keys = combo.split(separator: "+").map {
                    String($0).trimmingCharacters(in: .whitespacesAndNewlines)
                }.filter { !$0.isEmpty }
                guard !keys.isEmpty else {
                    throw CommandError.invalidParams("Empty 'combo' string")
                }
            } else {
                throw CommandError.invalidParams("Missing 'keys' or 'combo' param")
            }
            try inputController.keyCombo(keys)
            return (["pressed": .bool(true), "keys": .array(keys.map { .string($0) })], false)

        case "ax_hit_test":
            let x = try requireDouble(p, key: "x")
            let y = try requireDouble(p, key: "y")
            let normalized = p["normalized"]?.boolVal ?? false
            let pt = InputController.resolveScreenPoint(x: x, y: y, normalized: normalized)
            let info = try accessibilityBridge.hitTest(x: Double(pt.x), y: Double(pt.y))
            return (info.toJSONObject(), false)

        case "ax_snapshot":
            let maxDepth = p["max_depth"]?.intVal ?? 5
            let maxNodes = p["max_nodes"]?.intVal ?? 120
            let timeoutMs = p["timeout_ms"]?.intVal ?? 15
            let snapshot = try accessibilityBridge.snapshot(
                maxDepth: maxDepth,
                maxNodes: maxNodes,
                timeoutMs: timeoutMs
            )
            return (snapshot.toJSONObject(), false)

        case "set_overlay":
            let state = parseOverlayState(p)
            overlayHUD.update(state)
            return (state.toJSONObject(), false)

        case "open_app":
            let result = try openApp(params: p)
            return (result, false)

        case "shutdown":
            return (["shutting_down": .bool(true)], true)

        default:
            throw CommandError.unknownOp(cmd.op)
        }
    }

    private func requireDouble(_ params: [String: JSONValue], key: String) throws -> Double {
        guard let v = params[key]?.doubleVal, v.isFinite else {
            throw CommandError.invalidParams("Missing numeric param '\(key)'")
        }
        return v
    }

    private func requireDoubleAny(_ params: [String: JSONValue], keys: [String]) throws -> Double {
        for key in keys {
            if let v = params[key]?.doubleVal, v.isFinite {
                return v
            }
        }
        throw CommandError.invalidParams("Missing numeric param (\(keys.joined(separator: " / ")))")
    }

    private func parseMouseButton(_ raw: String?) throws -> MouseButton {
        guard let raw else { return .left }
        switch raw.lowercased() {
        case "left":
            return .left
        case "right":
            return .right
        case "middle", "center", "other":
            return .middle
        default:
            throw CommandError.invalidParams("Unsupported mouse button '\(raw)'")
        }
    }

    private func parseMouseSpeed(_ raw: String?, defaultSpeed: MouseSpeed) throws -> MouseSpeed {
        guard let raw else { return defaultSpeed }
        guard let speed = MouseSpeed(rawValue: raw.lowercased()) else {
            throw CommandError.invalidParams("Unsupported mouse speed '\(raw)'")
        }
        return speed
    }

    private func parseOverlayState(_ p: [String: JSONValue]) -> OverlayState {
        let active = p["active"]?.boolVal ?? false
        let status = p["status"]?.stringVal ?? ""
        let transcript = p["transcript"]?.stringVal ?? ""

        let targetBbox: [Double]?
        if let arr = p["target_bbox"]?.arrayVal {
            let nums = arr.compactMap { $0.doubleVal }
            targetBbox = nums.count == 4 ? nums : nil
        } else {
            targetBbox = nil
        }

        let clickPoint: [Double]?
        if let arr = p["click_point"]?.arrayVal {
            let nums = arr.compactMap { $0.doubleVal }
            clickPoint = nums.count >= 2 ? Array(nums.prefix(2)) : nil
        } else {
            clickPoint = nil
        }

        let latencyMs = p["latency_ms"]?.doubleVal

        let safetyCountdown: SafetyCountdownState?
        if let obj = p["safety_countdown"]?.objectVal,
           let label = obj["label"]?.stringVal,
           let remainingS = obj["remaining_s"]?.doubleVal,
           let totalS = obj["total_s"]?.doubleVal
        {
            safetyCountdown = SafetyCountdownState(
                label: label,
                remainingS: remainingS,
                totalS: totalS
            )
        } else {
            safetyCountdown = nil
        }

        var annotations: [OverlayAnnotation] = []
        if let arr = p["annotations"]?.arrayVal {
            for item in arr {
                if let obj = item.objectVal,
                   let bboxArr = obj["bbox"]?.arrayVal
                {
                    let bbox = bboxArr.compactMap { $0.doubleVal }
                    if bbox.count == 4 {
                        let text = obj["text"]?.stringVal ?? ""
                        annotations.append(OverlayAnnotation(bbox: bbox, text: text))
                    }
                }
            }
        }

        return OverlayState(
            active: active,
            status: status,
            transcript: transcript,
            targetBbox: targetBbox,
            clickPoint: clickPoint,
            latencyMs: latencyMs,
            safetyCountdown: safetyCountdown,
            annotations: annotations
        )
    }

    private func openApp(params: [String: JSONValue]) throws -> [String: JSONValue] {
        let bundleId = params["bundle_id"]?.stringVal
        let pathParam = params["path"]?.stringVal
        let nameParam = params["name"]?.stringVal ?? params["app"]?.stringVal

        var targetURL: URL?

        if let bundleId, !bundleId.isEmpty {
            targetURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId)
            if targetURL == nil {
                throw CommandError.appNotFound(bundleId)
            }
        } else if let pathParam, !pathParam.isEmpty {
            let url = URL(fileURLWithPath: pathParam)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw CommandError.appNotFound(pathParam)
            }
            targetURL = url
        } else if let nameParam, !nameParam.isEmpty {
            targetURL = resolveAppURL(named: nameParam)
        } else {
            throw CommandError.invalidParams("Missing 'name', 'bundle_id', or 'path'")
        }

        if let appURL = targetURL {
            let config = NSWorkspace.OpenConfiguration()
            config.activates = true
            let sem = DispatchSemaphore(value: 0)
            let box = OpenAppBox()

            NSWorkspace.shared.openApplication(at: appURL, configuration: config) { runningApp, error in
                if let error {
                    box.set(.failure(error))
                } else {
                    let appName = runningApp?.localizedName ?? appURL.deletingPathExtension().lastPathComponent
                    let pid = Int(runningApp?.processIdentifier ?? 0)
                    box.set(.success((appName, pid)))
                }
                sem.signal()
            }

            _ = sem.wait(timeout: .now() + 10.0)
            guard let res = box.get() else {
                throw CommandError.launchFailed("Timed out opening application")
            }
            let (resolvedName, resolvedPid) = try res.get()
            return [
                "opened": .bool(true),
                "app_name": .string(resolvedName),
                "pid": .int(resolvedPid),
            ]
        }

        guard let nameParam, !nameParam.isEmpty else {
            throw CommandError.appNotFound("")
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        proc.arguments = ["-a", nameParam]
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw CommandError.appNotFound(nameParam)
        }

        usleep(50_000)
        let running = NSWorkspace.shared.runningApplications.first {
            ($0.localizedName ?? "").caseInsensitiveCompare(nameParam) == .orderedSame
        }
        return [
            "opened": .bool(true),
            "app_name": .string(running?.localizedName ?? nameParam),
            "pid": .int(Int(running?.processIdentifier ?? 0)),
        ]
    }

    private func resolveAppURL(named name: String) -> URL? {
        let appSuffix = name.hasSuffix(".app") ? name : "\(name).app"
        let homeApps = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications")
        let searchDirs = [
            URL(fileURLWithPath: "/Applications"),
            URL(fileURLWithPath: "/System/Applications"),
            URL(fileURLWithPath: "/System/Applications/Utilities"),
            URL(fileURLWithPath: "/Applications/Utilities"),
            homeApps,
        ]
        for dir in searchDirs {
            let candidate = dir.appendingPathComponent(appSuffix)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        if let running = NSWorkspace.shared.runningApplications.first(where: {
            ($0.localizedName ?? "").caseInsensitiveCompare(name) == .orderedSame
        }), let bundleURL = running.bundleURL {
            return bundleURL
        }
        return nil
    }
}

private func runMain() -> Never {
    let options: DaemonCLIOptions
    do {
        options = try DaemonCLIOptions.parse(CommandLine.arguments)
    } catch {
        fputs("clickround-mac: \(describeError(error))\n", stderr)
        exit(2)
    }

    if options.doctorMode {
        let report = buildDoctorReport()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do {
            let data = try encoder.encode(report)
            if let text = String(data: data, encoding: .utf8) {
                print(text)
            }
            exit(0)
        } catch {
            fputs("clickround-mac: failed to encode doctor report: \(error)\n", stderr)
            exit(1)
        }
    }

    signal(SIGPIPE, SIG_IGN)
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)

    let maxSlotBytes = max(options.width * options.height * 4, 3840 * 2160 * 3)
    let ring: SharedFrameRing
    do {
        ring = try SharedFrameRing(
            shmName: options.shmName,
            maxPixelBytes: maxSlotBytes,
            slotCount: RING_SLOT_COUNT,
            create: true,
            unlinkOnClose: true
        )
    } catch {
        fputs("clickround-mac: failed to create shared frame ring: \(error)\n", stderr)
        exit(1)
    }

    MainActor.assumeIsolated {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)

        let hud = OverlayHUD()
        let runtime = DaemonRuntime(options: options, ring: ring, overlayHUD: hud)

        do {
            try runtime.start()
        } catch {
            fputs("clickround-mac: failed to start daemon: \(error)\n", stderr)
            ring.close()
            exit(1)
        }

        let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        sigintSource.setEventHandler {
            runtime.shutdown()
        }
        sigintSource.resume()

        let sigtermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        sigtermSource.setEventHandler {
            runtime.shutdown()
        }
        sigtermSource.resume()

        withExtendedLifetime((sigintSource, sigtermSource, runtime)) {
            app.run()
        }
    }
    exit(0)
}

runMain()
