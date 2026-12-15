import ClickroundCore
import CoreGraphics
import Foundation

public final class HumanYieldTap: @unchecked Sendable {
    public typealias InterruptHandler = @Sendable (String, Double, Double, UInt64) -> Void

    private static let moveThresholdPt: Double = 12.0
    private static let doubleEscapeWindowNs: UInt64 = 400_000_000
    private static let escapeKeyCode: Int64 = 0x35

    private let ring: SharedFrameRing
    private let lock = NSLock()
    private var onInterrupt: InterruptHandler?
    private var humanOverride: Bool = false
    private var moveAnchorPoint: CGPoint?
    private var lastEscTimeNs: UInt64 = 0

    private var machPort: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var tapRunLoop: CFRunLoop?
    private var tapThread: Thread?

    public init(ring: SharedFrameRing, onInterrupt: InterruptHandler? = nil) {
        self.ring = ring
        self.onInterrupt = onInterrupt
    }

    deinit {
        stop()
    }

    public func setOnInterrupt(_ handler: InterruptHandler?) {
        lock.lock()
        onInterrupt = handler
        lock.unlock()
    }

    public var isHumanOverride: Bool {
        lock.lock()
        defer { lock.unlock() }
        return humanOverride
    }

    public func clearHumanOverride() {
        lock.lock()
        humanOverride = false
        moveAnchorPoint = nil
        lastEscTimeNs = 0
        lock.unlock()
        ring.setFlag(FLAG_HUMAN_OVERRIDE, enabled: false)
    }

    public static func canCreateListenTap() -> Bool {
        let mask = CGEventMask(1) << CGEventMask(CGEventType.mouseMoved.rawValue)
        let callback: CGEventTapCallBack = { _, _, event, _ in
            Unmanaged.passUnretained(event)
        }
        guard let port = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: nil
        ) else {
            return false
        }
        CFMachPortInvalidate(port)
        return true
    }

    @discardableResult
    public func start() -> Bool {
        lock.lock()
        if machPort != nil {
            lock.unlock()
            return true
        }
        lock.unlock()

        let events: [CGEventType] = [
            .mouseMoved,
            .leftMouseDown,
            .rightMouseDown,
            .otherMouseDown,
            .leftMouseDragged,
            .rightMouseDragged,
            .otherMouseDragged,
            .scrollWheel,
            .keyDown,
        ]
        var mask: CGEventMask = 0
        for eventType in events {
            mask |= (CGEventMask(1) << CGEventMask(eventType.rawValue))
        }

        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else {
                return Unmanaged.passUnretained(event)
            }
            let tap = Unmanaged<HumanYieldTap>.fromOpaque(refcon).takeUnretainedValue()
            tap.handleEvent(type: type, event: event)
            return Unmanaged.passUnretained(event)
        }

        guard let port = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: Unmanaged.passUnretained(self).toOpaque()
        ) else {
            return false
        }

        guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0) else {
            CFMachPortInvalidate(port)
            return false
        }

        let readySem = DispatchSemaphore(value: 0)
        let thread = Thread { [weak self] in
            let rl = CFRunLoopGetCurrent()
            CFRunLoopAddSource(rl, source, .commonModes)
            CGEvent.tapEnable(tap: port, enable: true)

            self?.lock.lock()
            self?.tapRunLoop = rl
            self?.lock.unlock()

            readySem.signal()
            CFRunLoopRun()
        }
        thread.name = "com.clickround.humanyieldtap"
        thread.qualityOfService = .userInteractive

        lock.lock()
        self.machPort = port
        self.runLoopSource = source
        self.tapThread = thread
        lock.unlock()

        thread.start()
        readySem.wait()
        return true
    }

    public func stop() {
        lock.lock()
        let port = machPort
        let source = runLoopSource
        let rl = tapRunLoop
        machPort = nil
        runLoopSource = nil
        tapRunLoop = nil
        tapThread = nil
        lock.unlock()

        if let port {
            CGEvent.tapEnable(tap: port, enable: false)
            CFMachPortInvalidate(port)
        }
        if let rl, let source {
            CFRunLoopRemoveSource(rl, source, .commonModes)
        }
        if let rl {
            CFRunLoopStop(rl)
        }
    }

    private func handleEvent(type: CGEventType, event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            lock.lock()
            let port = machPort
            lock.unlock()
            if let port {
                CGEvent.tapEnable(tap: port, enable: true)
            }
            return
        }

        if event.getIntegerValueField(.eventSourceUserData) == CLICKROUND_EVENT_MAGIC {
            if type == .mouseMoved
                || type == .leftMouseDragged
                || type == .rightMouseDragged
                || type == .otherMouseDragged
            {
                lock.lock()
                moveAnchorPoint = event.location
                lock.unlock()
            }
            return
        }

        let loc = event.location
        let nowNs = DispatchTime.now().uptimeNanoseconds

        switch type {
        case .mouseMoved:
            var shouldTrip = false
            lock.lock()
            if let anchor = moveAnchorPoint {
                let dist = hypot(loc.x - anchor.x, loc.y - anchor.y)
                if dist >= Self.moveThresholdPt {
                    shouldTrip = true
                }
            } else {
                moveAnchorPoint = loc
            }
            lock.unlock()
            if shouldTrip {
                tripOverride(reason: "mouse_moved", x: loc.x, y: loc.y, timestampNs: nowNs)
            }

        case .leftMouseDown, .rightMouseDown, .otherMouseDown:
            tripOverride(reason: "mouse_click", x: loc.x, y: loc.y, timestampNs: nowNs)

        case .leftMouseDragged, .rightMouseDragged, .otherMouseDragged:
            tripOverride(reason: "mouse_drag", x: loc.x, y: loc.y, timestampNs: nowNs)

        case .scrollWheel:
            tripOverride(reason: "scroll", x: loc.x, y: loc.y, timestampNs: nowNs)

        case .keyDown:
            let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
            if keyCode == Self.escapeKeyCode {
                var doubleEscape = false
                lock.lock()
                if lastEscTimeNs != 0 && (nowNs &- lastEscTimeNs) <= Self.doubleEscapeWindowNs {
                    lastEscTimeNs = 0
                    doubleEscape = true
                } else {
                    lastEscTimeNs = nowNs
                }
                lock.unlock()
                if doubleEscape {
                    tripOverride(reason: "double_escape", x: loc.x, y: loc.y, timestampNs: nowNs)
                }
            }

        default:
            break
        }
    }

    private func tripOverride(reason: String, x: Double, y: Double, timestampNs: UInt64) {
        lock.lock()
        let wasAlreadyOverridden = humanOverride
        humanOverride = true
        let handler = onInterrupt
        lock.unlock()

        ring.setFlag(FLAG_HUMAN_OVERRIDE, enabled: true)

        if !wasAlreadyOverridden {
            handler?(reason, x, y, timestampNs)
        }
    }
}
